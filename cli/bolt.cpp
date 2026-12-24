// SPDX-License-Identifier: GPL-3.0-only
// bolt train JOB [--data DIR] [--epochs N] [--gpus 1|2]
//       addestra il job (job.json, docs/bolt-formato.md). Scrive accanto: model.pnam (il migliore) e checkpoint.bin (a fine
//       epoca); se il checkpoint c'e' gia', riprende da li'. Avanzamento in progress.json; command.json
//       {"action": "pause"|"stop"} lo ferma (control.h)
// bolt check JOB [--data DIR] [--json]    il job si puo' addestrare? Tutti i problemi trovati; non usa la scheda
// bolt watch JOB                          segue un addestramento in corso, anche di un altro processo
// bolt --version
// Uscita: 0 finito, in pausa o fermato; 1 errore; 2 comando sbagliato; 3 job non valido.
//
// JOB e' la cartella (o il file job.json). Vale anche per il job del ParaNAM Trainer (spec.json + fast-cpu-template.json): li'
// i file restano member-0/model_parametric.pnam, pnam-resume.bin e resume-0.json. Forma di prima, senza comando, ancora letta:
// bolt JOB [--dati DIR] [--epochs N], e --guarda JOB. Per le prove, dopo il JOB:
//   --check DIR      esegue i passi di DIR/batches.txt e scrive grad1.f32 e params.f32 (tests/compare_train.py)
//   --misura FILE    loudness e gain di un .pnam dello stesso job (tests/compare_export.py)
//   --ordine FILE    batch scelti da un file, uno per riga
//   --modello FILE   scrive modello coi pesi iniziali e forme dei tensori, senza scheda (tests/check_job.py)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "bolt_job.h"
#include "control.h"
#include "export.h"
#include "gpu_a2.h"
#include "job.h"
#include "onda.h"
#include "schermata.h"

using pnam::Vector;

namespace
{
// Tutte le catture in un blocco solo: ogni file d'ingresso una volta, poi i bersagli
struct Data
{
    Vector values;
    std::vector<uint32_t> inputs, targets;    // inizio di ogni cattura nel blocco

    void Add(const std::vector<pnam::Capture>& captures, std::map<std::pair<std::string, size_t>, std::vector<uint32_t>>& seen)
    {
        for (const pnam::Capture& capture : captures)
        {
            // Stesso file e stessa lunghezza: e' lo stesso ingresso se i campioni coincidono
            auto& candidates = seen[{ capture.inputPath.string(), capture.input.size() }];
            uint32_t at = UINT32_MAX;
            for (uint32_t c : candidates)
                if (std::equal(capture.input.begin(), capture.input.end(), values.begin() + c))
                    at = c;
            if (at == UINT32_MAX)
            {
                at = (uint32_t)values.size();
                values.insert(values.end(), capture.input.begin(), capture.input.end());
                candidates.push_back(at);
            }
            inputs.push_back(at);
            targets.push_back((uint32_t)values.size());
            values.insert(values.end(), capture.target.begin(), capture.target.end());
        }
    }
};

struct Window
{
    size_t capture, position;
};

// La rete per le viste della schermata: il Full, o il Lite se si addestra solo lui
void Picture(pnam::Screen& screen, pnam::Job& job)
{
    const size_t side = job.active[1] ? 1 : 0, channels = side ? 8 : 3;
    pnam::Branch& branch = job.branches[side];
    static const int kernels[] = { 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6 };
    static const int dilations[] = { 1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239 };
    pnam::Screen::Net& net = screen.net;
    net.name = side ? "Full" : "Lite";

    // ordine .nam: rechannel, poi per strato convoluzione, ingresso delle condizioni e 1x1, poi la testa
    size_t at = channels;
    for (size_t l = 0; l < 23; l++)
    {
        const size_t size = channels * channels * kernels[l] + channels + channels + channels * channels + channels;
        net.layers.push_back({ at, at + size });
        net.dilations.push_back(dilations[l]);
        at += size;
    }
    if (at + channels * 16 + 1 != branch.params[0].size())
    {
        net.layers.clear(), net.dilations.clear();
        return;    // rete di un'altra forma: niente viste
    }
    net.generated = branch.Positions();
    // ingresso e uscita dei dati hanno fondi scala diversi (dBu): si riportano agli stessi volt
    double volts = 1;
    if (job.metadata.contains("input_level_dbu") && job.metadata.contains("output_level_dbu")
        && job.metadata["input_level_dbu"].is_number() && job.metadata["output_level_dbu"].is_number())
        volts = std::pow(10.0, (job.metadata["output_level_dbu"].get<double>() - job.metadata["input_level_dbu"].get<double>()) / 20);
    net.play = [channels, scale = job.headScale[side], volts](const std::vector<float>& weights, const std::vector<float>& input)
        {
            std::vector<float> out = pnam::Wave(weights, (int)channels, scale, input);
            for (float& v : out)
                v = (float)(v * volts);
            return out;
        };

    const pnam::Json specs = job.payload.at("config").at("params");
    for (const pnam::Json& spec : specs)
    {
        pnam::Screen::Net::Knob knob;
        knob.name = spec.at("name");
        knob.steps = spec.value("type", "continuous") == "switch";
        knob.low = knob.steps ? 0 : spec.at("min").get<double>();
        const std::vector<std::string> positions = knob.steps ? pnam::Positions(spec) : std::vector<std::string>();
        knob.high = knob.steps ? (double)positions.size() - 1 : spec.at("max").get<double>();
        const pnam::Json& start = spec.at("default");
        if (knob.steps && start.is_string())
            knob.nominal = (double)(std::find(positions.begin(), positions.end(), start.get<std::string>()) - positions.begin());
        else
            knob.nominal = start.get<double>();
        knob.value = knob.nominal;
        net.knobs.push_back(knob);
    }
    const auto own = std::make_shared<pnam::Branch>(branch);    // il disegno gira su un altro filo
    net.sync = [own, &branch] { own->params = branch.params; };
    net.read = [own, specs](const std::vector<double>& values, std::vector<float>& weights, std::vector<float>& hidden)
        {
            pnam::Json named = pnam::Json::object();
            for (size_t i = 0; i < values.size(); i++)
                named[specs[i].at("name").get<std::string>()] = values[i];
            weights = own->Forward(pnam::Controls(named, specs));
            hidden = own->Inputs().size() > 1 ? own->Inputs()[1] : std::vector<float>();
        };
}

// Le righe del pannello di [i]
void Describe(pnam::Screen& screen, const pnam::Job& job, const pnam::fs::path& dir, const std::string& device)
{
    screen.info = { "scheda: " + device,
        std::string("rete: ") + (!job.active[0] ? "solo Full" : !job.active[1] ? "solo Lite" : "Full + Lite")
            + (job.half ? "   attivazioni a 16 bit" : "   32 bit"),
        "catture: " + std::to_string(job.train.size()) + "   validazioni: " + std::to_string(job.validation.size()),
        "batch: " + std::to_string(job.batch) + "   NY: " + std::to_string(job.frames) + " campioni",
        "lavoro: " + pnam::Utf8(dir) };
}

class Trainer
{
public:
    // gpus: "2" = batch diviso fra due schede; "prova" = la stessa scheda aperta due volte (controllo)
    Trainer(pnam::Job& job, const pnam::fs::path& stimulusPath, const std::string& gpus) :
        job(job), stimulus(pnam::ReadWav(stimulusPath, job.sampleRate))
    {
        std::map<std::pair<std::string, size_t>, std::vector<uint32_t>> seen;
        data.Add(job.train, seen);
        data.Add(job.validation, seen);
        data.values.resize(data.values.size() + job.frames + pnam::ReceptiveField);    // coda per le finestre finali

        std::printf("Dati sulla GPU: %.0f MB per rete\n", data.values.size() * sizeof(float) / 1e6);
        if (job.half)
            std::printf("Attivazioni fp16, gradienti di strato bf16\n");
        if (gpus == "2" || gpus == "prova")
        {
            if (job.batch % 2)
                throw std::runtime_error("con due schede il batch deve essere pari");
            second = std::make_unique<gpugrad::GpuDevice>(false, false, gpus == "2" ? 1 : 0);
            std::printf("Batch diviso: %s + %s\n", device.GetName().c_str(), second->GetName().c_str());
        }
        if (!job.active[0] || !job.active[1])
            std::printf("Si addestra solo %s\n", job.active[1] ? "il Full" : "il Lite");
        if (job.active[0])
        {
            lite = std::make_unique<pnam::GpuA2<3>>(device, job.batch, job.frames, job.headScale[0], job.half);
            lite->SetData(data.values.data(), data.values.size());
        }
        if (job.active[1])
        {
            full = std::make_unique<pnam::GpuA2<8>>(device, job.batch, job.frames, job.headScale[1], job.half);
            full->SetData(data.values.data(), data.values.size());
        }
        if (second)
        {
            auto part = [&](auto& pair, gpugrad::GpuDevice& on, float headScale)
                {
                    using A2 = typename std::decay_t<decltype(pair)>::element_type;
                    pair = std::make_unique<A2>(on, job.batch / 2, job.frames, headScale, job.half);
                    pair->SetData(data.values.data(), data.values.size());
                    pair->SetSplit(job.batch);
                };
            if (job.active[0])
            {
                part(liteParts[0], device, job.headScale[0]);
                part(liteParts[1], *second, job.headScale[0]);
            }
            if (job.active[1])
            {
                part(fullParts[0], device, job.headScale[1]);
                part(fullParts[1], *second, job.headScale[1]);
            }
        }
    }

    // Un aggiornamento su un batch di finestre di una sola cattura. gradients, se dato, riceve quelli dei parametri.
    void Step(const Window* windows, Vector* gradients = nullptr, bool apply = true)
    {
        const size_t c = windows[0].capture;
        const pnam::Capture& capture = job.train[c];
        std::vector<size_t> starts(job.batch);
        for (size_t w = 0; w < job.batch; w++)
            starts[w] = data.inputs[c] + windows[w].position;
        // bersaglio = ingresso + shift (in aritmetica a 32 bit, come negli shader)
        const uint32_t shift = data.targets[c] - data.inputs[c] + (uint32_t)pnam::ReceptiveField;

        std::vector<Vector*> params;
        std::vector<std::vector<Vector>> perBranch(2);
        std::vector<const Vector*> grads;
        std::vector<double> rates;
        const double audio = job.audioRate * std::pow(job.audioGamma,
            job.isStatic ? (double)epoch : std::floor((double)updates / job.audioStepSize));
        const double hyper = job.hyperRate * std::pow(job.hyperGamma, std::floor((double)updates / job.hyperStepSize));

        for (size_t side = 0; side < 2; side++)
        {
            if (!job.active[side])
                continue;
            pnam::Branch& branch = job.branches[side];
            auto t0 = std::chrono::steady_clock::now();
            const Vector& weights = branch.Forward(capture.controls);
            conditioner += Micro(t0);
            Vector gradient(weights.size());
            const double spectral = capture.synthetic ? 0.0 : job.mrstftWeight;

            if (second && side == 0)
                Split(liteParts, lite->times, weights, starts, shift, capture, spectral, gradient, c);
            else if (second)
                Split(fullParts, full->times, weights, starts, shift, capture, spectral, gradient, c);
            else if (side == 0)
                lite->Step(weights, starts.data(), shift, capture.mseScale, spectral, gradient, c, capture.emphScale, job.preEmphasis);
            else
                full->Step(weights, starts.data(), shift, capture.mseScale, spectral, gradient, c, capture.emphScale, job.preEmphasis);

            t0 = std::chrono::steady_clock::now();
            perBranch[side] = branch.Backward(gradient);
            conditioner += Micro(t0);
            for (size_t i = 0; i < branch.params.size(); i++)
            {
                params.push_back(&branch.params[i]);
                grads.push_back(&perBranch[side][i]);
                rates.push_back(i == 0 ? audio : hyper);
            }
        }

        if (gradients)
            for (const Vector* g : grads)
                gradients->insert(gradients->end(), g->begin(), g->end());

        const auto t1 = std::chrono::steady_clock::now();
        if (!apply)
            return;
        // I pesi che non contano nell'uscita restano fermi: gradiente a zero prima, valore rimesso dopo (decadimento)
        std::vector<float> kept;
        for (size_t side = 0; side < 2; side++)
            for (const auto& [from, to] : job.inactive[side])
            {
                if (!job.active[side])
                    continue;
                std::fill(perBranch[side][0].begin() + from, perBranch[side][0].begin() + to, 0.0f);
                kept.insert(kept.end(), job.branches[side].params[0].begin() + from, job.branches[side].params[0].begin() + to);
            }
        adam.Update(params, grads, rates, job.decay, job.clip);
        auto value = kept.begin();
        for (size_t side = 0; side < 2; side++)
            for (const auto& [from, to] : job.inactive[side])
            {
                if (!job.active[side])
                    continue;
                std::copy_n(value, to - from, job.branches[side].params[0].begin() + from);
                value += to - from;
            }
        optimizer += Micro(t1);
        updates++;
    }

    // ESR media delle validazioni, [Lite, Full]; only = una rete sola
    std::pair<double, double> Validate(size_t only = 2)
    {
        double sum[2] = { 0, 0 };
        size_t count = 0;

        for (size_t v = 0; v < job.validation.size(); v++)
        {
            const pnam::Capture& capture = job.validation[v];
            const size_t c = job.train.size() + v, length = capture.target.size() - pnam::ReceptiveField;
            double energy = 0;
            for (size_t i = pnam::ReceptiveField; i < capture.target.size(); i++)
                energy += (double)capture.target[i] * capture.target[i];
            if (energy == 0)
                continue;
            count++;

            for (size_t side = 0; side < 2; side++)
            {
                if (!job.active[side] || (only < 2 && side != only))
                    continue;
                const Vector& weights = job.branches[side].Forward(capture.controls);
                Vector outputs(job.batch * job.frames);
                std::vector<size_t> starts(job.batch);
                double error = 0;

                for (size_t first = 0; first < length; first += job.batch * job.frames)
                {
                    // le finestre oltre la fine ripetono l'ultima e non si contano
                    for (size_t w = 0; w < job.batch; w++)
                        starts[w] = data.inputs[c] + std::min(first + w * job.frames, (length - 1) / job.frames * job.frames);
                    if (side == 0)
                        lite->Predict(weights, starts.data(), outputs.data());
                    else
                        full->Predict(weights, starts.data(), outputs.data());

                    for (size_t i = 0; i < job.batch * job.frames && first + i < length; i++)
                    {
                        const double d = (double)outputs[i] - capture.target[pnam::ReceptiveField + first + i];
                        error += d * d;
                    }
                }
                sum[side] += error / energy;
            }
        }
        return { sum[0] / count, sum[1] / count };
    }

    // Uscita di un ramo alle manopole date per un ingresso qualunque
    Vector Render(size_t side, const Vector& weights, const Vector& x)
    {
        const size_t rf = pnam::ReceptiveField, window = job.frames + rf;
        Vector padded(rf + x.size() + job.batch * job.frames, 0.0f), inputs(job.batch * window), outputs(job.batch * job.frames), result(x.size());
        std::copy(x.begin(), x.end(), padded.begin() + rf);

        for (size_t first = 0; first < x.size(); first += job.batch * job.frames)
        {
            for (size_t w = 0; w < job.batch; w++)
            {
                const size_t at = std::min(first + w * job.frames, x.size());
                std::copy_n(padded.begin() + at, window, inputs.begin() + w * window);
            }
            if (side == 0)
                lite->Forward(weights, inputs.data(), outputs.data());
            else
                full->Forward(weights, inputs.data(), outputs.data());
            std::copy_n(outputs.begin(), std::min(outputs.size(), x.size() - first), result.begin() + first);
        }
        return result;
    }

    // Loudness e gain di un ramo alle manopole di default
    pnam::Level Measure(size_t side, const Vector& weights)
    {
        return pnam::Measure(stimulus, [&](const Vector& x)
            {
                Vector y = Render(side, weights, x);
                for (float& value : y)
                    value = (float)(value / job.normalization);    // statico: livello della cattura
                return y;
            });
    }

    void SaveCheckpoint(const pnam::fs::path& path) const
    {
        pnam::Writer out;
        out.Value(pnam::CheckpointV2);
        out.Value(job.signature);
        out.Value(job.validationSignature);
        out.Value((uint64_t)epoch);
        out.Value((uint64_t)updates);
        out.Value((uint64_t)adam.step);
        for (size_t side = 0; side < 2; side++)
        {
            for (const Vector& p : job.branches[side].params)
                out.Floats(p);
            out.Value(best[side].esr);
            out.Value(best[side].epoch);
            out.Value(best[side].level);
            out.Floats(best[side].chunk);
        }
        for (const auto& [m, v] : adam.moments)
        {
            out.Floats(m);
            out.Floats(v);
        }
        pnam::WriteAtomic(path, out.bytes);
    }

    // false: le validazioni non sono quelle del checkpoint, e il suo ESR migliore non si confronta con quelli nuovi
    bool LoadCheckpoint(const pnam::fs::path& path)
    {
        pnam::Reader in;
        std::ifstream file(path, std::ios::binary);
        in.bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());

        uint64_t done = 0, applied = 0, steps = 0;
        const auto [network, validation] = in.Header();
        if (network && job.signature && network != job.signature)
            throw pnam::JobError({ "checkpoint di un'altra rete o di altre manopole (" + pnam::Utf8(path) + ")" });
        in.Value(done);
        in.Value(applied);
        in.Value(steps);
        std::vector<size_t> sizes;
        for (size_t side = 0; side < 2; side++)
        {
            for (Vector& p : job.branches[side].params)
            {
                in.Floats(p, p.size());
                if (job.active[side])    // Adam ha solo i pesi che si addestrano
                    sizes.push_back(p.size());
            }
            in.Value(best[side].esr);
            in.Value(best[side].epoch);
            in.Value(best[side].level);
            in.Floats(best[side].chunk);
        }
        adam.moments.clear();
        for (size_t size : sizes)
        {
            std::pair<Vector, Vector> moment;
            in.Floats(moment.first, size);
            in.Floats(moment.second, size);
            adam.moments.push_back(std::move(moment));
        }
        epoch = done;
        updates = applied;
        adam.step = steps;
        return !validation || !job.validationSignature || validation == job.validationSignature;
    }

    // L'ESR del modello migliore sulle validazioni di adesso
    void MeasureBest()
    {
        for (size_t side = 0; side < 2; side++)
        {
            if (!job.active[side] || !best[side].epoch)
                continue;
            const std::vector<Vector> params = job.branches[side].params;
            float headScale = 0;
            pnam::Unpack(best[side].chunk, job.branches[side], headScale);
            const auto [lite, full] = Validate(side);
            best[side].esr = side ? full : lite;
            job.branches[side].params = params;
        }
    }

    void WriteModel(const pnam::fs::path& path) const
    {
        pnam::WriteAtomic(path, pnam::BuildPnam(job, best, "Bolt (" + DeviceName() + ")"));
    }

    // Tiene i pesi delle larghezze migliorate e riscrive il .pnam
    bool Keep(const double (&esr)[2], const pnam::fs::path& pnamPath)
    {
        bool changed = false;
        const Vector nominal = pnam::NominalControls(job.payload.at("config").value("params", pnam::Json::array()));

        for (size_t side = 0; side < 2; side++)
        {
            if (!job.active[side] || !(esr[side] < best[side].esr))
                continue;
            pnam::Branch& branch = job.branches[side];
            best[side] = { esr[side], epoch, pnam::Chunk(branch, job.headScale[side]), Measure(side, branch.Forward(nominal)) };
            changed = true;
        }
        if (changed && (!job.active[0] || best[0].epoch) && (!job.active[1] || best[1].epoch))
            WriteModel(pnamPath);
        return changed;
    }

    void Train(size_t epochs, const pnam::fs::path& jobDir)
    {
        const pnam::fs::path checkpoint = jobDir / (job.native ? "checkpoint.bin" : "pnam-resume.bin");
        const pnam::fs::path pnamPath = job.native ? jobDir / "model.pnam" : jobDir / "member-0" / (job.isStatic ? "model.nam" : "model_parametric.pnam");
        const size_t primary = job.active[1] ? 1 : 0;    // la larghezza che dà ESR "migliore" ed export
        if (pnam::fs::exists(checkpoint))
        {
            const bool comparable = LoadCheckpoint(checkpoint);
            if (!comparable)
            {
                MeasureBest();
                std::printf("Validazioni diverse da quelle del checkpoint: il migliore e' stato rimisurato\n");
            }
            if (best[primary].epoch && (!comparable || !pnam::fs::exists(pnamPath)))
                WriteModel(pnamPath);
            std::printf("Ripresa dall'epoca %zu (migliore %s %.6f all'epoca %llu)\n", epoch, primary ? "Full" : "Lite", best[primary].esr,
                (unsigned long long)best[primary].epoch);
        }
        pnam::Control control(jobDir, DeviceName());
        control.Resume(epoch);

        pnam::Screen screen;
        pnam::Screen::State view;
        view.epochs = epochs;
        view.epoch = epoch;
        if (screen)
        {
            screen.full.active = job.active[1];
            screen.lite.active = job.active[0];
            Describe(screen, job, jobDir, DeviceName());
            screen.info.push_back("modello: " + pnam::Utf8(pnamPath));
            for (const pnam::Json& record : control.History())
            {
                if (job.active[1] && record.at("full").is_number())
                    screen.full.history.push_back(record.at("full"));
                if (job.active[0] && record.at("lite").is_number())
                    screen.lite.history.push_back(record.at("lite"));
            }
            screen.full.best = best[1].esr, screen.full.bestEpoch = (size_t)best[1].epoch;
            screen.lite.best = best[0].esr, screen.lite.bestEpoch = (size_t)best[0].epoch;
        }
        if (screen && !job.isStatic)
        {
            Picture(screen, job);
            screen.Snapshot();
        }
        bool quit = false;    // chiesto da tastiera

        // Ferma subito: l'epoca a metà si butta, si riparte dal checkpoint dell'ultima finita (come il worker)
        auto interrupted = [&]
            {
                const std::string request = quit ? std::string("stop") : control.Request();
                if (request.empty())
                    return false;
                control.Write({ { "status", request == "pause" ? "paused" : "stopped" }, { "eta", nullptr }, { "batch_fraction", 0 } });
                screen.Close();
                std::printf("%s dopo l'epoca %zu\n", request == "pause" ? "In pausa" : "Fermato", epoch);
                return true;
            };

        while (epoch < epochs)
        {
            std::mt19937 rand(job.seed + (uint32_t)epoch * 1009);
            std::vector<std::vector<Window>> batches;

            for (size_t c = 0; c < job.train.size(); c++)
            {
                const size_t size = job.train[c].input.size();
                std::vector<Window> windows;
                for (size_t at = 0; at + pnam::ReceptiveField + job.frames <= size; at += job.frames)
                    windows.push_back({ c, at });
                std::shuffle(windows.begin(), windows.end(), rand);
                for (size_t first = 0; first + job.batch <= windows.size(); first += job.batch)
                    batches.emplace_back(windows.begin() + first, windows.begin() + first + job.batch);
            }
            std::shuffle(batches.begin(), batches.end(), rand);
            if (order.is_open())    // "cattura posizione..." per batch, un'epoca dopo l'altra
                for (auto& batch : batches)
                {
                    std::string line;
                    std::getline(order, line);
                    std::istringstream in(line);
                    size_t capture = 0, position = 0, n = 0;
                    in >> capture;
                    while (n < batch.size() && in >> position)
                        batch[n++] = { capture, position };
                    pnam::Require(n == batch.size(), "--ordine: righe mancanti o corte");
                }

            control.Write({ { "status", "running" }, { "epoch", epoch + 1 }, { "epochs", epochs }, { "train_batches", batches.size() },
                { "batches_completed", 0 }, { "batch_fraction", 0 } });
            auto begin = std::chrono::steady_clock::now();
            auto checked = begin, reported = begin;
            char pressed = 0;
            view.step = 0;
            view.steps = batches.size();
            screen.Draw(view);
            for (size_t done = 0; done < batches.size(); done++)
            {
                const auto now = std::chrono::steady_clock::now();
                if (done == 0 || now - checked >= std::chrono::milliseconds(250))
                {
                    char key = pressed ? pressed : screen.Key();
                    pressed = 0;
                    if (key == 'p')
                    {
                        // Pausa sul posto: la scheda resta ferma e il tempo non conta nella velocità
                        const auto since = std::chrono::steady_clock::now();
                        view.paused = true;
                        screen.Draw(view);
                        do
                        {
                            std::this_thread::sleep_for(std::chrono::milliseconds(100));
                            key = screen.Key();
                        } while (key == 0 && control.Request().empty());
                        view.paused = false;
                        begin += std::chrono::steady_clock::now() - since;
                        screen.Draw(view);
                    }
                    quit = quit || key == 'q';
                    if (interrupted())
                        return;
                    checked = now;
                }
                Step(batches[done].data());
                if (const char key = screen.Key())    // le viste rispondono subito; p e q li tratta il giro dopo
                    pressed = key;
                screen.Tick();
                if (std::chrono::duration<double>(now - reported).count() >= 0.5)
                {
                    const double speed = (done + 1) / std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
                    control.Write({ { "batches_completed", done + 1 }, { "batch_fraction", (double)(done + 1) / batches.size() },
                        { "iterations_per_second", speed },
                        { "eta", ((double)(epochs - epoch) * batches.size() - (done + 1)) / speed } });
                    view.step = done + 1;
                    view.speed = speed;
                    view.eta = ((double)(epochs - epoch) * batches.size() - (done + 1)) / speed;
                    screen.Update(view);
                    reported = now;
                }
            }
            const auto middle = std::chrono::steady_clock::now();
            const auto [esrLite, esrFull] = Validate();
            epoch++;
            const bool improved = Keep({ esrLite, esrFull }, pnamPath);
            SaveCheckpoint(checkpoint);
            if (!job.native)
                control.Save("resume-0.json", { { "completed_epoch", epoch }, { "restart_epoch", epoch + 1 }, { "global_step", updates },
                { "adam_step", adam.step }, { "best_esr", best[primary].esr } });
            const auto end = std::chrono::steady_clock::now();

            const double training = std::chrono::duration<double>(middle - begin).count();
            auto text = [&](size_t side, double esr) { return job.active[side] ? std::to_string(esr) : std::string("-"); };
            if (!screen)
            {
                std::printf("Epoca %zu/%zu: %zu passi, %.1f it/s, %.1f s + validazione %.1f s | ESR Full=%s Lite=%s%s\n", epoch, epochs,
                    batches.size(), batches.size() / training, training, std::chrono::duration<double>(end - middle).count(),
                    text(1, esrFull).c_str(), text(0, esrLite).c_str(), improved ? " (migliore)" : "");
                PrintProfile(training, batches.size());
                std::fflush(stdout);
            }
            else
                conditioner = optimizer = 0, lite ? (void)(lite->times = {}) : void(), full ? (void)(full->times = {}) : void();
            control.Epoch(epoch, job.active[1] ? pnam::Json(esrFull) : pnam::Json(), job.active[0] ? pnam::Json(esrLite) : pnam::Json(),
                best[primary].esr);
            const double seconds = std::chrono::duration<double>(end - begin).count();
            view.epoch = epoch;
            view.step = 0;
            view.speed = batches.size() / training;
            view.eta = (double)(epochs - epoch) * seconds;
            {
                const auto lock = screen.Lock();
                if (job.active[1])
                    screen.full.history.push_back(esrFull);
                if (job.active[0])
                    screen.lite.history.push_back(esrLite);
                screen.full.best = best[1].esr, screen.full.bestEpoch = (size_t)best[1].epoch;
                screen.lite.best = best[0].esr, screen.lite.bestEpoch = (size_t)best[0].epoch;
            }
            screen.Snapshot();
            screen.Draw(view);
            control.Write({ { "batches_completed", batches.size() }, { "batch_fraction", 1 }, { "global_step", updates },
                { "iterations_per_second", batches.size() / training }, { "eta", (double)(epochs - epoch) * seconds },
                { "export", best[primary].epoch ? pnam::Json(pnam::Utf8(pnamPath)) : pnam::Json() } });
        }
        control.Write({ { "status", "completed" }, { "eta", 0 } });
        screen.Close();
        if (screen)
            std::printf("Finito. Il migliore e' in %s\n", pnam::Utf8(pnamPath).c_str());
    }

    // Microsecondi per passo, dall'inizio dell'ultima epoca
    void PrintProfile(double seconds, size_t steps)
    {
        double accounted = conditioner + optimizer;
        std::printf("  profilo (us per passo): totale %.0f | ipernetwork %.0f | Adam %.0f", seconds * 1e6 / steps, conditioner / steps, optimizer / steps);
        auto print = [&](const char* name, pnam::StepTimes& t)
            {
                accounted += t.write + t.record + t.submit + t.read;
                std::printf("\n    %s: scrittura %.0f, registrazione %.0f, invio e attesa %.0f (GPU %.0f), lettura %.0f", name, t.write / steps,
                    t.record / steps, t.submit / steps, t.gpu / steps, t.read / steps);
                t = {};
            };
        if (lite)
            print("Lite", lite->times);
        if (full)
            print("Full", full->times);
        std::printf("\n    resto %.0f\n", (seconds * 1e6 - accounted) / steps);
        conditioner = optimizer = 0;
    }

    std::ifstream order;

    // Il passo col batch diviso: le due meta' partono insieme, si scambiano le norme della convergenza spettrale e i
    // gradienti si sommano
    template <typename Pair>
    void Split(Pair& pair, pnam::StepTimes& times, const Vector& weights, const std::vector<size_t>& starts, uint32_t shift,
        const pnam::Capture& capture, double spectral, Vector& gradient, size_t slot)
    {
        const auto begin = std::chrono::steady_clock::now();
        for (size_t p = 0; p < 2; p++)
            pair[p]->StepStart(weights, starts.data() + p * (job.batch / 2), shift, capture.mseScale, spectral, slot,
                capture.emphScale, job.preEmphasis);
        float norms[2][6], whole[6];
        for (size_t p = 0; p < 2; p++)
            pair[p]->StepNorms(norms[p]);
        for (size_t i = 0; i < 6; i++)
            whole[i] = std::sqrt(norms[0][i] * norms[0][i] + norms[1][i] * norms[1][i]);
        for (size_t p = 0; p < 2; p++)
            pair[p]->StepMiddle(whole);
        Vector other(gradient.size());
        pair[0]->StepEnd(gradient);
        pair[1]->StepEnd(other);
        for (size_t i = 0; i < gradient.size(); i++)
            gradient[i] += other[i];
        times.submit += Micro(begin);
    }

    std::string DeviceName() const { return device.GetName(); }

private:
    pnam::Job& job;
    Data data;
    gpugrad::GpuDevice device;
    std::unique_ptr<gpugrad::GpuDevice> second;
    std::unique_ptr<pnam::GpuA2<3>> lite;
    std::unique_ptr<pnam::GpuA2<8>> full;
    std::unique_ptr<pnam::GpuA2<3>> liteParts[2];
    std::unique_ptr<pnam::GpuA2<8>> fullParts[2];
    pnam::Adam adam;
    size_t updates = 0, epoch = 0;
    pnam::Best best[2];
    Vector stimulus;
    double conditioner = 0, optimizer = 0;

    static double Micro(std::chrono::steady_clock::time_point from)
    {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count();
    }
};

void WriteFloats(const pnam::fs::path& path, const Vector& values)
{
    std::ofstream(path, std::ios::binary).write((const char*)values.data(), (std::streamsize)(values.size() * sizeof(float)));
}

void Check(pnam::Job& job, Trainer& trainer, const pnam::fs::path& dir)
{
    std::ifstream file(dir / "batches.txt");
    std::string line;
    Vector first;
    bool isFirst = true;
    // Con un file "gradienti" in DIR: nessun aggiornamento, in grad1.f32 il gradiente di ogni riga
    const bool only = pnam::fs::exists(dir / "gradienti");

    while (std::getline(file, line))
    {
        std::istringstream in(line);
        size_t capture, position;
        std::vector<Window> windows;
        in >> capture;
        while (in >> position)
            windows.push_back({ capture, position });
        if (windows.size() != job.batch)
            throw std::runtime_error("batches.txt: righe con un numero di finestre diverso dal batch");
        trainer.Step(windows.data(), isFirst || only ? &first : nullptr, !only);
        isFirst = false;
    }

    Vector params;
    for (size_t side = 0; side < 2; side++)
        for (const Vector& p : job.branches[side].params)
                params.insert(params.end(), p.begin(), p.end());
    WriteFloats(dir / "grad1.f32", first);
    WriteFloats(dir / "params.f32", params);
}

// Carica i pesi di un .pnam di questo job e stampa loudness e gain di ogni larghezza
void Report(const pnam::Job& job, Trainer& trainer, const pnam::fs::path& path)
{
    pnam::Json payload = pnam::ReadJson(path);
    for (size_t side = 0; side < 2; side++)
    {
        float headScale = 0;
        pnam::Branch branch = pnam::LoadBranch(payload, side, job.shapes, headScale);
        const pnam::Level level = trainer.Measure(side, branch.Forward(pnam::NominalControls(payload.at("config").at("params"))));
        std::printf("MISURA %zu %.10f %.10f\n", side, level.loudness, level.gain);
    }
}
}

// Segue dai file del job un addestramento che gira in un altro processo (anche lanciato dallo studio). Non usa la
// scheda e non scrive niente: si apre e si chiude quando si vuole
void Watch(const pnam::fs::path& dir)
{
    pnam::Job job = pnam::LoadJob(dir, {});
    pnam::Screen screen;
    pnam::Require((bool)screen, "per guardare serve un terminale");
    if (!job.isStatic)
        Picture(screen, job);
    screen.full.active = job.active[1];
    screen.lite.active = job.active[0];
    Describe(screen, job, dir, "?");

    const pnam::fs::path progressPath = dir / "progress.json", checkpoint = dir / (job.native ? "checkpoint.bin" : "pnam-resume.bin");
    pnam::Screen::State view;
    view.watching = true;
    pnam::fs::file_time_type loaded{};
    bool first = true;
    auto read = std::chrono::steady_clock::time_point();

    for (;;)
    {
        if (screen.Key() == 'q')
            return;
        if (std::chrono::steady_clock::now() - read < std::chrono::milliseconds(500))
        {
            screen.Tick();
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        read = std::chrono::steady_clock::now();
        std::error_code error;

        // i pesi dell'ultima epoca finita (se il file è a metà si riprova al giro dopo)
        const auto written = pnam::fs::last_write_time(checkpoint, error);
        if (!error && written != loaded)
        {
            try
            {
                pnam::Reader in;
                std::ifstream file(checkpoint, std::ios::binary);
                in.bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
                uint64_t ignored = 0;
                in.Header();
                for (int i = 0; i < 3; i++)
                    in.Value(ignored);
                for (size_t side = 0; side < 2; side++)
                {
                    for (Vector& p : job.branches[side].params)
                        in.Floats(p, p.size());
                    pnam::Best best;
                    in.Value(best.esr);
                    in.Value(best.epoch);
                    in.Value(best.level);
                    in.Floats(best.chunk);
                }
                loaded = written;
                if (!job.isStatic)
                    screen.Snapshot();
            }
            catch (const std::exception&)
            {
            }
        }

        std::ifstream file(progressPath, std::ios::binary);
        const pnam::Json p = file ? pnam::Json::parse(file, nullptr, false) : pnam::Json();
        if (!p.is_object())
        {
            view.note = "in attesa che Bolt parta";
            view.paused = true;
        }
        else
        {
            const auto lock = screen.Lock();
            screen.info[0] = "scheda: " + p.value("device_name", "?") + "   (in osservazione)";
            auto number = [&](const char* key) { return p.contains(key) && p[key].is_number() ? p[key].get<double>() : 0.0; };
            const std::string status = p.value("status", "");
            view.epochs = (size_t)number("epochs");
            view.epoch = (size_t)number("completed_epoch");
            view.steps = (size_t)number("train_batches");
            view.step = status == "running" && number("batch_fraction") < 1 ? (size_t)number("batches_completed") : 0;
            view.speed = number("iterations_per_second");
            view.eta = status == "running" && p.contains("eta") && p["eta"].is_number() ? p["eta"].get<double>() : -1;

            const auto touched = pnam::fs::last_write_time(progressPath, error);
            const auto quiet = error ? 0 : std::chrono::duration_cast<std::chrono::seconds>(pnam::fs::file_time_type::clock::now()
                - touched).count();
            view.note = status == "completed" ? "FINITO" : status == "paused" ? "IN PAUSA (da riprendere rilanciandolo)"
                : status == "stopped" ? "FERMATO" : status == "failed" ? "ERRORE: " + p.value("error", "") : quiet > 30 ? "non scrive da " + std::to_string(quiet) + " s: Bolt è chiuso?" : "";
            view.paused = !view.note.empty();

            for (pnam::Screen::Width* width : { &screen.full, &screen.lite })
            {
                const char* key = width == &screen.full ? "full" : "lite";
                width->history.clear();
                width->best = 0;
                width->bestEpoch = 0;
                for (const pnam::Json& record : p.value("esr_history", pnam::Json::array()))
                {
                    if (!width->active || !record.contains(key) || !record[key].is_number())
                        continue;
                    const double esr = record[key];
                    width->history.push_back(esr);
                    if (!width->bestEpoch || esr < width->best)
                        width->best = esr, width->bestEpoch = record.value("epoch", (size_t)0);
                }
            }
        }
        if (first || view.paused)
            screen.Draw(view), first = false;
        else
            screen.Update(view);
    }
}

// Il controllo del job, senza scheda: in chiaro o in JSON
int CheckJob(const pnam::fs::path& path, const pnam::fs::path& dataDir, bool json)
{
    std::vector<std::string> problems;
    pnam::Job job;
    try
    {
        job = pnam::IsBoltJob(path) ? pnam::BoltJobReader::Load(path, dataDir, false) : pnam::LoadParanamJob(path, dataDir);
    }
    catch (const pnam::JobError& e)
    {
        problems = e.problems;
    }
    catch (const std::exception& e)
    {
        problems = { e.what() };
    }
    if (json)
        std::printf("%s\n", pnam::Json({ { "ok", problems.empty() }, { "problems", problems } }).dump(-1, ' ', false, pnam::Json::error_handler_t::replace).c_str());
    else if (problems.empty())
        std::printf("Il job si puo' addestrare: %s, %zu epoche\n",
            !job.active[0] ? "solo Full" : !job.active[1] ? "solo Lite" : "Full + Lite", job.epochs);
    else
        std::printf("%s\n", pnam::JobError::Join(problems).c_str());
    return problems.empty() ? 0 : 3;
}

int Usage()
{
    std::fprintf(stderr, "uso: bolt train JOB [--data CARTELLA] [--epochs N] [--gpus 1|2]\n"
                         "     bolt check JOB [--data CARTELLA] [--json]\n"
                         "     bolt watch JOB\n"
                         "     bolt --version\n");
    return 2;
}

int main(int argc, char** argv)
{
    std::vector<std::string> args(argv + 1, argv + argc);
    if (args.empty())
        return Usage();
    if (args[0] == "--version")
    {
        std::printf("Bolt, job versione %d\n", pnam::JobVersion);
        return 0;
    }

    // Comando e job; senza comando vale la forma di prima
    std::string command = "train";
    if (args[0] == "train" || args[0] == "check" || args[0] == "watch" || args[0] == "--guarda")
    {
        command = args[0] == "--guarda" ? "watch" : args[0];
        args.erase(args.begin());
    }
    if (args.empty() || args[0].starts_with("--"))
        return Usage();
    const pnam::fs::path path = args[0];

    pnam::fs::path dataDir, stepsDir, measure, orderPath, modelPath;
    std::string gpus = std::getenv("PNAM_GPU") ? std::getenv("PNAM_GPU") : "1";
    size_t epochs = 0;
    bool json = false;
    for (size_t i = 1; i < args.size(); i++)
    {
        const std::string option = args[i];
        if (option == "--json" && command == "check")
        {
            json = true;
            continue;
        }
        const bool training = command == "train";
        const bool known = ((option == "--data" || option == "--dati") && command != "watch") || (training && (option == "--epochs"
            || option == "--gpus" || option == "--check" || option == "--misura" || option == "--ordine" || option == "--modello"));
        if (!known || i + 1 == args.size())
        {
            std::fprintf(stderr, known ? "%s: manca il valore\n" : "opzione sconosciuta: %s\n", option.c_str());
            return Usage();
        }
        const std::string value = args[++i];
        if (option == "--epochs" || option == "--gpus")
        {
            if (value.empty() || value.size() > 7 || value.find_first_not_of("0123456789") != std::string::npos || std::stoul(value) == 0
                || (option == "--gpus" && value != "1" && value != "2"))
            {
                std::fprintf(stderr, "%s: valore non valido \"%s\"\n", option.c_str(), value.c_str());
                return Usage();
            }
            if (option == "--epochs")
                epochs = std::stoul(value);
            else
                gpus = value;
        }
        else
            (option == "--check" ? stepsDir : option == "--misura" ? measure : option == "--ordine" ? orderPath
                : option == "--modello" ? modelPath : dataDir) = value;
    }

    bool started = false;    // da qui un errore si scrive anche in progress.json
    try
    {
        if (command == "check")
            return CheckJob(path, dataDir, json);
        const pnam::fs::path inner = pnam::fs::is_directory(path / "job") ? path / "job" : path;    // la cartella del blocco
        if (command == "watch")
        {
            Watch(pnam::JobDir(inner));
            return 0;
        }

        started = stepsDir.empty() && measure.empty() && modelPath.empty();
        pnam::Job job = pnam::LoadJob(path, dataDir);
        if (!modelPath.empty())
        {
            pnam::WriteAtomic(pnam::fs::absolute(modelPath), pnam::Json({ { "model", job.payload }, { "shapes", job.shapes } }).dump());
            return 0;
        }
        Trainer trainer(job, pnam::fs::path(argv[0]).parent_path() / "loudness_input.wav", gpus);
        std::printf("%s: %zu catture, %zu validazioni, batch %zu, NY %zu\n", trainer.DeviceName().c_str(), job.train.size(),
            job.validation.size(), job.batch, job.frames);

        if (!stepsDir.empty())
            Check(job, trainer, stepsDir);
        else if (!measure.empty())
            Report(job, trainer, measure);
        else
        {
            if (!orderPath.empty())
                trainer.order.open(orderPath);
            trainer.Train(epochs ? epochs : job.epochs, pnam::JobDir(path));
        }
        return 0;
    }
    catch (const std::exception& e)
    {
        std::fflush(stdout);
        std::fprintf(stderr, "errore: %s\n", e.what());
        if (started && pnam::fs::is_directory(pnam::JobDir(path)))
            pnam::Control::Failed(pnam::JobDir(path), e.what());
        return dynamic_cast<const pnam::JobError*>(&e) ? 3 : 1;
    }
}

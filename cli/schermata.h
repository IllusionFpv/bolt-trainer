// SPDX-License-Identifier: GPL-3.0-only
// Schermata dell'addestramento nel terminale: barre, velocità, ESR con la curva, pausa e stop da tastiera. Solo quando
// l'uscita è un terminale (con lo studio e in cloud va in un file: restano le righe di sempre). PNAM_SCHERMATA=0 la spegne,
// PNAM_SCHERMATA=1 la accende comunque. Full in blu, Lite in arancione, sempre con il nome accanto. Dove il terminale
// disegna le immagini sixel (Windows Terminal, xterm, foot...) barre, curve, mappe e razzo sono immagini, altrove
// caratteri; PNAM_SIXEL=0/1 sceglie, PNAM_VISTA=0/1/2 la vista di partenza.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <conio.h>
#include <io.h>
#include <windows.h>
#else
#include <poll.h>
#include <termios.h>
#include <unistd.h>
#endif

#include "sixel.h"

namespace pnam
{
class Screen
{
public:
    struct Width
    {
        bool active = false;
        std::vector<double> history;    // un ESR per epoca
        double best = 0;
        size_t bestEpoch = 0;
    };

    struct State
    {
        size_t epoch = 0, epochs = 0, step = 0, steps = 0;    // epoch = quelle finite
        double speed = 0, eta = -1;
        bool paused = false;       // motore spento: in pausa, o niente sta girando
        bool watching = false;     // si guarda soltanto un addestramento di un altro processo
        std::string note;          // il suo stato, quando non sta girando
    };

    // La rete da disegnare: le manopole, dove sta ogni strato nel vettore dei pesi e come leggerli a manopole date
    struct Net
    {
        struct Knob
        {
            std::string name;
            double low = 0, high = 1, value = 0, nominal = 0;
            bool steps = false;    // un commutatore: va a scatti
        };

        std::string name;    // Full o Lite
        std::vector<Knob> knobs;
        std::vector<std::pair<size_t, size_t>> layers;    // [inizio, fine) dei pesi di ogni strato
        std::vector<int> dilations;
        size_t generated = 0;    // pesi che genera l'ipernetwork
        // l'uscita della rete con quei pesi (per disegnare la forma d'onda)
        std::function<std::vector<float>(const std::vector<float>& weights, const std::vector<float>& input)> play;
        // hidden = uscita del primo strato nascosto dell'ipernetwork
        std::function<void(const std::vector<double>& values, std::vector<float>& weights, std::vector<float>& hidden)> read;
    };

    Width full, lite;
    std::vector<std::string> info;    // per il pannello di [i]
    Net net;

    // A fine epoca: i pesi a manopole nominali, per vedere quanto sono cambiati nell'ultima
    void Snapshot()
    {
        if (!active || !net.read)
            return;
        std::vector<float> weights, hidden;
        net.read(Values(false), weights, hidden);
        version++;    // pesi nuovi: la forma d'onda va ricalcolata
        older = previous.empty() ? weights : previous;
        previous = std::move(weights);
    }

    Screen()
    {
        const char* forced = std::getenv("PNAM_SCHERMATA");
#ifdef _WIN32
        active = forced ? std::string(forced) == "1" : _isatty(_fileno(stdout)) != 0;
        if (!active)
            return;
        SetConsoleOutputCP(CP_UTF8);
        const HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mode = 0;
        if (GetConsoleMode(out, &mode) && !SetConsoleMode(out, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) && !forced)
            active = false;    // console vecchia senza le sequenze ANSI
        keys = _isatty(_fileno(stdin)) != 0;
#else
        active = forced ? std::string(forced) == "1" : isatty(STDOUT_FILENO) != 0;
        keys = active && isatty(STDIN_FILENO) != 0 && tcgetattr(STDIN_FILENO, &before) == 0;
        if (keys)
        {
            termios raw = before;    // un tasto alla volta, senza eco (Ctrl+C resta)
            raw.c_lflag &= ~(tcflag_t)(ICANON | ECHO);
            tcsetattr(STDIN_FILENO, TCSANOW, &raw);
        }
#endif
        if (!active)
            return;
        std::array<int, 3> back = { 12, 12, 12 };
        if (keys)
        {
            // gli attributi del terminale: il 4 vuol dire sixel
            const std::string reply = Ask("\x1b[c", 'c');
            const size_t at = reply.find('?');
            graphics = at != std::string::npos && (";" + reply.substr(at + 1, reply.size() - at - 2) + ";").find(";4;") != std::string::npos;
        }
        if (const char* choice = std::getenv("PNAM_SIXEL"))
            graphics = std::string(choice) == "1";
        if (const char* start = std::getenv("PNAM_VISTA"))
            view = std::clamp(std::atoi(start), 0, Views - 1);
        if (graphics && keys)
        {
            // il colore di sfondo, per le immagini
            const std::string reply = Ask("\x1b]11;?\x07", '\x07');
            const size_t at = reply.find("rgb:");
            unsigned r = 0, g = 0, b = 0;
            if (at != std::string::npos && std::sscanf(reply.c_str() + at, "rgb:%4x/%4x/%4x", &r, &g, &b) == 3)
                back = { (int)(r >> 8), (int)(g >> 8), (int)(b >> 8) };
        }
        palette = sixel::MakePalette(back);
    }

    ~Screen()
    {
#ifndef _WIN32
        if (keys)
            tcsetattr(STDIN_FILENO, TCSANOW, &before);
#endif
    }

    Screen(const Screen&) = delete;
    Screen& operator=(const Screen&) = delete;

    explicit operator bool() const { return active; }

    // 'p' o 'q' se premuti, oppure 0. V e le frecce cambiano vista e manopole qui dentro
    char Key()
    {
        if (!active || !keys)
            return 0;
        char result = 0;
        bool changed = false;
        for (int c = Read(); c; c = Read())
        {
            if (c == 'p' || c == 'P')
                result = 'p';
            else if (c == 'q' || c == 'Q')
                result = 'q';
            else if (c == 'i' || c == 'I')
                details = !details, changed = true;
            else if ((c == 'v' || c == 'V') && net.read)
                view = details ? view : (view + 1) % Views, details = false, changed = true;
            else if (view >= 2 && !net.knobs.empty() && c >= Up)
            {
                if (c == Up || c == Down)
                    selected = (selected + (c == Up ? net.knobs.size() - 1 : 1)) % net.knobs.size();
                else
                {
                    Net::Knob& knob = net.knobs[selected];
                    const double step = knob.steps ? 1 : (knob.high - knob.low) / 20;
                    knob.value = std::clamp(knob.value + (c == Right ? step : -step), knob.low, knob.high);
                }
                changed = true;
            }
        }
        if (changed && drawn)
            Draw(last);
        return result;
    }

    // Per l'animazione: ridisegna l'ultima schermata se è passato abbastanza tempo (si può chiamare a ogni passo)
    void Tick()
    {
        // le mappe delle altre viste costano di più e cambiano piano
        if (active && drawn && std::chrono::steady_clock::now() - painted >= std::chrono::milliseconds(!graphics || !view ? 120 : view == 3 ? 160 : 400))
            Draw(last);
    }

    // Stato nuovo senza ridisegnare subito (lo fa il prossimo Tick, col suo ritmo)
    void Update(const State& state) { last = state; }

    // Ridisegna sul posto
    void Draw(const State& state)
    {
        if (!active)
            return;
        last = state;
        painted = std::chrono::steady_clock::now();
        std::vector<std::string> lines;
        pictures.clear();
        Top(lines, state);
        if (details)
            Details(lines, state);
        else if (view == 1)
            Weights(lines);
        else if (view >= 2)
            Knobs(lines);
        else if (graphics)
        {
            Chart(lines);
            Flight(lines, state);
        }
        else
        {
            Curve(lines, full, "Full", "\x1b[38;5;39m");
            Curve(lines, lite, "Lite", "\x1b[38;5;208m");
            Sky(lines, state);
        }
        Footer(lines, state);
    }

private:
    static constexpr int Up = 1000, Down = 1001, Left = 1002, Right = 1003;
    static constexpr const char* Blue = "\x1b[38;5;39m";
    static constexpr const char* Orange = "\x1b[38;5;208m";
    static constexpr const char* Grey = "\x1b[38;5;245m";
    static constexpr const char* Plain = "\x1b[0m";

    // La testata di tutte le viste: le linguette, le due barre, velocità, tempo ed ESR
    void Top(std::vector<std::string>& lines, const State& state)
    {
        static const char* names[Views] = { "avanzamento", "pesi", "manopole e suono", "rete" };
        std::string tabs = std::string("\x1b[1m") + "Bolt" + Plain + "  ";
        for (int i = 0; i < (net.read ? Views : 1); i++)
            tabs += !details && i == view ? std::string("\x1b[7m ") + names[i] + " " + Plain : std::string(Grey) + " " + names[i] + " " + Plain;
        tabs += std::string("  ") + (details ? "\x1b[7m (i) \x1b[0m" : "(i)");
        lines.push_back(tabs);

        const double part = state.steps ? (double)state.step / state.steps : 0;
        const double total = state.epochs ? (state.epoch + part) / state.epochs : 0;
        std::string bars = "Totale " + Progress(lines.size(), 7, total, sixel::VioletRamp, 22) + Format(" %3.0f%%   ", 100 * total);
        bars += "Epoca " + Progress(lines.size(), 7 + 22 + 8 + 6, part, sixel::CyanRamp, 22) + Format(" %3.0f%%", 100 * part);
        lines.push_back(bars);

        std::string stats = Format("epoca %zu/%zu", state.epoch, state.epochs);
        stats += state.speed > 0 ? Format("   %.0f it/s", state.speed) : std::string("   - it/s");
        if (state.eta >= 0)
            stats += "   mancano " + Time(state.eta);
        if (full.active && !full.history.empty())
            stats += std::string("   ") + Blue + "Full" + Plain + Format(" %.5f", full.history.back());
        if (lite.active && !lite.history.empty())
            stats += std::string("   ") + Orange + "Lite" + Plain + Format(" %.5f", lite.history.back());
        lines.push_back(stats);

        std::string rule = Grey;
        for (int i = 0; i < 74; i++)
            rule += "─";
        lines.push_back(rule + Plain);
    }

    // Il pannello di [i]: quello che serve sapere una volta, non a ogni sguardo
    void Details(std::vector<std::string>& lines, const State& state)
    {
        lines.push_back("");
        for (const std::string& line : info)
            lines.push_back("  " + line);
        lines.push_back(Format("  passo %zu di %zu nell'epoca", state.step, state.steps));
        lines.push_back(std::string("  grafica: ") + (graphics ? "sixel" : "a caratteri"));
        lines.push_back("");
    }

    void Footer(std::vector<std::string>& lines, const State& state)
    {
        std::string help = state.watching ? (state.note.empty() ? std::string() : state.note + "   ") + "[q] chiudi la vista"
            : state.paused ? "IN PAUSA   [p] riprendi   [q] ferma" : "[p] pausa   [q] ferma";
        if (net.read)
            help += "   [v] vista";
        help += "   [i] info";
        if (view >= 2 && !details)
            help += "   [↑↓] manopola  [←→] gira";
        lines.push_back(keys ? help : "");

        Show(lines);
    }

    // Riscrive sul posto: le righe cambiate e le immagini cambiate. Se cambia la disposizione, tutto
    void Show(const std::vector<std::string>& lines)
    {
        std::string layout = std::to_string(view) + (details ? "i" : "") + "/" + std::to_string(lines.size());
        for (const Picture& picture : pictures)
            layout += Format(" %zu,%zu", picture.line, picture.column);
        const bool all = layout != shownLayout;

        // la prima volta si pulisce il terminale: le righe d'avvio stanno nel pannello di [i]
        std::string text = drawn ? Format("\x1b[%zuF", drawn) : std::string("\x1b[H\x1b[2J");
        if (all)
            text += "\x1b[J", shownPictures.assign(pictures.size(), "");
        for (size_t i = 0; i < lines.size(); i++)
            text += all || i >= shown.size() || lines[i] != shown[i] ? lines[i] + "\x1b[K\n" : std::string("\x1b[1E");
        for (size_t i = 0; i < pictures.size(); i++)
        {
            const Picture& picture = pictures[i];
            if (picture.data == shownPictures[i])
                continue;
            text += "\x1b" "7" + Format("\x1b[%zuF", lines.size() - picture.line) + Format("\x1b[%zuC", picture.column) + picture.data
                + "\x1b" "8";
            shownPictures[i] = picture.data;
        }
        shown = lines;
        shownLayout = layout;
        drawn = lines.size();
        std::fwrite(text.data(), 1, text.size(), stdout);
        std::fflush(stdout);
    }

    // Manda una domanda al terminale e aspetta la risposta (finisce con last), al massimo mezzo secondo
    std::string Ask(const char* question, char last)
    {
        std::fputs(question, stdout);
        std::fflush(stdout);
        std::string reply;
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        while (std::chrono::steady_clock::now() < until)
        {
#ifdef _WIN32
            const int c = _kbhit() ? _getch() : 0;
#else
            pollfd in{ STDIN_FILENO, POLLIN, 0 };
            unsigned char byte = 0;
            const int c = poll(&in, 1, 0) > 0 && ::read(STDIN_FILENO, &byte, 1) == 1 ? (int)byte : 0;
#endif
            if (!c)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            reply += (char)c;
            if (c == last)
                break;
        }
        return reply;
    }

    // ---- le immagini. Il terminale conta 10x20 pixel per carattere ----

    static constexpr int CellWidth = 10, CellHeight = 20;

    struct Picture
    {
        size_t line = 0, column = 0;
        std::string data;
    };

    // Mette un'immagine a (riga, colonna) e ritorna il salto che ne occupa le colonne in una riga di testo
    std::string Place(size_t line, size_t column, const sixel::Canvas& canvas)
    {
        pictures.push_back({ line, column, canvas.Encode(palette) });
        return Gap(canvas.width / CellWidth);
    }

    static std::string Gap(int columns) { return Format("\x1b[%dC", columns); }

    // Una barra nello stile della rete: binario sottile, riempimento sfumato dalle estremità tonde, una pallina in testa e
    // una scintilla che la percorre (solo nelle viste che si ridisegnano spesso)
    std::string Progress(size_t line, size_t column, double fraction, int ramp, int columns)
    {
        if (!graphics)
            return Bar(fraction, columns);
        sixel::Canvas canvas(columns * CellWidth, CellHeight);
        const double middle = CellHeight / 2.0, left = 10, right = canvas.width - 11;
        const double head = left + std::clamp(fraction, 0.0, 1.0) * (right - left);
        for (int x = (int)left; x <= (int)right; x++)
            canvas.Dot(x, middle, 3.5, sixel::LightRamp, 0.14);
        if (fraction > 0)
        {
            for (int x = (int)left; x <= (int)head; x++)
                canvas.Dot(x, middle, 3.5, ramp, 0.35 + 0.65 * (x - left) / std::max(head - left, 1.0));
            if (!details && (view == 0 || view == 3) && !last.paused)
            {
                const double pulse = std::fmod(std::chrono::duration<double>(painted.time_since_epoch()).count() * 0.7, 1.0);
                canvas.Dot(left + pulse * (head - left), middle, 1.8, sixel::LightRamp, 0.9);
            }
        }
        canvas.Ball(head, middle, 6, ramp, 1.0);
        return Place(line, column, canvas);
    }

    // ESR di adesso e migliore, poi il grafico di tutte le epoche: Full blu continuo, Lite arancione tratteggiato
    void Chart(std::vector<std::string>& lines)
    {
        double low = INFINITY, high = 0;
        for (const Width* width : { &full, &lite })
        {
            if (!width->active)
                continue;
            const bool isFull = width == &full;
            std::string line = std::string(isFull ? Blue : Orange) + (isFull ? "Full ───" : "Lite ┄┄┄") + Plain;
            if (width->history.empty())
                line += "  ESR -  (arriva a fine epoca)";
            else
                line += Format("  ESR %.5f", width->history.back());
            if (width->bestEpoch)
                line += Format("   migliore %.5f all'epoca %zu", width->best, width->bestEpoch);
            lines.push_back(line);
            for (double v : width->history)
                if (std::isfinite(v) && v > 0)
                    low = std::min(low, v), high = std::max(high, v);
        }

        constexpr int Rows = 7, Left = 8, Columns = 64;
        sixel::Canvas canvas(Columns * CellWidth, Rows * CellHeight);
        canvas.Line(0, 0, 0, canvas.height - 1, sixel::Dark);
        canvas.Line(0, canvas.height - 1, canvas.width - 1, canvas.height - 1, sixel::Dark);
        if (high > 0)
        {
            const double bottom = std::log(low * 0.9), top = std::log(std::max(high * 1.1, low * 2));
            auto row = [&](double v) { return (int)((top - std::log(v)) / (top - bottom) * (canvas.height - 7)) + 3; };
            for (double grid : { 1.0, 0.3, 0.1, 0.03, 0.003, 0.001, 0.0003 })
                canvas.Line(1, row(grid), canvas.width - 1, row(grid), sixel::Dim, 1, 0);
            canvas.Line(1, row(0.01), canvas.width - 1, row(0.01), sixel::Grey, 1, 6);    // l'obiettivo
            for (const Width* width : { &lite, &full })
            {
                const size_t count = width->active ? width->history.size() : 0;
                if (!count)
                    continue;
                const bool isFull = width == &full;
                std::vector<double> xs, ys;
                for (size_t i = 0; i < count; i++)
                {
                    xs.push_back(4 + (count > 1 ? (double)i / (count - 1) * (canvas.width - 10) : 0));
                    ys.push_back(row(std::max(width->history[i], 1e-9)));
                }
                // cubica monotona (Fritsch-Carlson): tonda, per tutti i punti e senza picchi inventati fra l'uno e l'altro
                std::vector<double> slope(count, 0.0);
                for (size_t i = 1; i + 1 < count; i++)
                {
                    const double a = (ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1]), b = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]);
                    slope[i] = a * b > 0 ? 2 * a * b / (a + b) : 0;
                }
                if (count > 1)
                {
                    slope[0] = (ys[1] - ys[0]) / (xs[1] - xs[0]);
                    slope[count - 1] = (ys[count - 1] - ys[count - 2]) / (xs[count - 1] - xs[count - 2]);
                }
                double px = xs[0], py = ys[0];
                size_t i = 0;
                for (double x = xs[0]; count > 1 && x <= xs[count - 1]; x += 0.5)
                {
                    while (i + 2 < count && x > xs[i + 1])
                        i++;
                    const double h = xs[i + 1] - xs[i], t = (x - xs[i]) / h, u = 1 - t;
                    const double y = ys[i] * (1 + 2 * t) * u * u + slope[i] * h * t * u * u + ys[i + 1] * t * t * (3 - 2 * t)
                        - slope[i + 1] * h * t * t * u;
                    const int steps = (int)(std::fabs(y - py) + std::fabs(x - px)) + 1;
                    for (int k = 0; k < steps; k++)
                    {
                        const double sx = px + (x - px) * k / steps, sy = py + (y - py) * k / steps;
                        if (isFull || ((int)sx / 7) % 2 == 0)    // il Lite e' tratteggiato
                            canvas.Dot(sx, sy, 1.1, isFull ? sixel::BlueRamp : sixel::OrangeRamp, 1.0);
                    }
                    px = x, py = y;
                }
                const size_t best = width->bestEpoch ? width->bestEpoch - 1 : 0;
                if (best < count)
                    canvas.Dot(xs[best], ys[best], 4.5, sixel::LightRamp, 1.0),
                    canvas.Dot(xs[best], ys[best], 2.2, isFull ? sixel::BlueRamp : sixel::OrangeRamp, 1.0);
            }
        }
        const size_t first = lines.size();
        const std::string gap = Place(first, Left, canvas);
        for (int r = 0; r < Rows; r++)
        {
            std::string label(Left, ' ');
            if (high > 0 && (r == 0 || r == Rows - 1))
                label = Format("%7.4f ", r == 0 ? high : low);
            else if (r == Rows / 2)
                label = "  ESR   ";
            lines.push_back(label + gap);
        }
    }

    // Il razzo, pixel art ingrandita: vola verso destra, ondeggia, più it/s più va veloce; in pausa a motore spento
    void Flight(std::vector<std::string>& lines, const State& state)
    {
        Advance(state);
        static const char* rocket[14] = {
            "..........BBBBB",
            "...........BBBBBB",
            "............BBBBBB",
            "........GWWWWWWWWWWWWBB",
            ".......GGWWWWWWKKKWWWWBBB",
            "......dGGWWWWWKCCCKWWWWBBBB",
            "......dGGWWWWWKCHCKWWWWBBBBBB",
            "......dGGWWWWWKCCCKWWWWBBBBBB",
            "......dGGWWWWWWKKKWWWWWBBBB",
            ".......GGGGGGGGGGGGGGGBBB",
            "........GGGGGGGGGGGGGBB",
            "............BBBBBB",
            "...........BBBBBB",
            "..........BBBBB",
        };
        static const char* flames[2][4] = { { "..OOO.", "OOYYYY", "OOYYYY", "..OOO." }, { "...OO.", ".OOOYY", ".OOOYY", "...OO." } };
        auto colour = [](char c) -> int
            {
                switch (c)
                {
                case 'W': case 'H': return sixel::White;
                case 'G': return sixel::Light;
                case 'B': return sixel::Blue;
                case 'K': case 'd': return sixel::Dark;
                case 'C': return sixel::Cyan;
                case 'O': return sixel::Orange;
                case 'Y': return sixel::Yellow;
                default: return -1;
                }
            };

        constexpr int Columns = 72, Rows = 4, Scale = 4, Length = 30 * Scale;
        sixel::Canvas canvas(Columns * CellWidth, Rows * CellHeight);
        for (int i = 0; i < 44; i++)    // stelle su due piani: scorrono all'indietro e brillano ognuna col suo ritmo
        {
            const int depth = 1 + i % 2, x = (int)std::fmod(i * 197.0 + canvas.width * 100 - flown * depth * 3, canvas.width);
            const int y = 3 + (i * 53) % (canvas.height - 7);
            const double shine = 0.5 + 0.5 * std::sin(clock * (1.7 + i % 5 * 0.6) + i * 2.4);
            if (i % 7 == 3)    // le grosse: nucleo, alone e quattro raggi che si allungano
            {
                const int ray = 2 + (int)std::lround(4 * shine);
                canvas.Dot(x, y, 4, sixel::CyanRamp, 0.12 + 0.2 * shine);
                canvas.Rect(x - ray, y, 2 * ray + 1, 1, sixel::Ramp(sixel::LightRamp, 0.3 + 0.55 * shine));
                canvas.Rect(x, y - ray, 1, 2 * ray + 1, sixel::Ramp(sixel::LightRamp, 0.3 + 0.55 * shine));
                canvas.Dot(x, y, 1.6, sixel::LightRamp, 0.6 + 0.4 * shine);
            }
            else
                canvas.Rect(x, y, depth, depth, sixel::Ramp(sixel::LightRamp, 0.18 + (depth == 2 ? 0.6 : 0.35) * shine));
        }
        const int x = (int)std::fmod(flown * CellWidth, canvas.width + Length) - Length;
        const int y = 12 + (int)std::lround(10 * std::sin(clock * 2));
        const int frame = (int)(clock * 8) & 1;
        // le scintille che la fiamma lascia dietro: si allargano, rimpiccioliscono e da gialle diventano arancioni
        for (int i = 0; i < 22 && !state.paused; i++)
        {
            const double age = std::fmod(clock * (1.1 + i % 4 * 0.23) + i * 0.618, 1.0);
            const double sx = x + 2 * Scale - age * (55 + i % 5 * 14);
            const double sy = y + 7 * Scale + std::sin(i * 2.7) * (3 + 17 * age) + std::sin(clock * 6 + i) * 2;
            if (sx >= 0)
                canvas.Dot(sx, sy, 2.3 * (1 - age) + 0.5, age < 0.4 ? sixel::AmberRamp : sixel::OrangeRamp, 1 - 0.65 * age);
        }
        for (int row = 0; row < 14; row++)
        {
            const std::string body = rocket[row];
            for (int column = 0; column < 30; column++)
            {
                char c = column < (int)body.size() ? body[column] : '.';
                if (column < 6 && row >= 5 && row < 9 && !state.paused)
                    c = flames[frame][row - 5][column];
                if (colour(c) >= 0)
                    canvas.Rect(x + column * Scale, y + row * Scale, Scale, Scale, (uint8_t)colour(c));
            }
        }
        const std::string gap = Place(lines.size(), 0, canvas);
        for (int r = 0; r < Rows; r++)
            lines.push_back(gap);
    }

    // Fa avanzare il razzo
    void Advance(const State& state)
    {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::min(std::chrono::duration<double>(now - moved).count(), 0.5);
        moved = now;
        if (!state.paused)
        {
            flown += elapsed * std::clamp(state.speed / 20, 4.0, 30.0);
            clock += elapsed;
        }
    }

    // Il prossimo tasto in attesa: il carattere, una delle frecce oppure 0
    int Read()
    {
#ifdef _WIN32
        if (!_kbhit())
            return 0;
        const int c = _getch();
        if (c != 0 && c != 224)
            return c;
        switch (_getch())
        {
        case 72: return Up;
        case 80: return Down;
        case 75: return Left;
        case 77: return Right;
        default: return ' ';
        }
#else
        auto byte = []
            {
                pollfd in{ STDIN_FILENO, POLLIN, 0 };
                unsigned char b = 0;
                return poll(&in, 1, 0) > 0 && ::read(STDIN_FILENO, &b, 1) == 1 ? (int)b : 0;
            };
        const int c = byte();
        if (c != 27)
            return c;
        byte();    // '['
        switch (byte())
        {
        case 'A': return Up;
        case 'B': return Down;
        case 'D': return Left;
        case 'C': return Right;
        default: return ' ';
        }
#endif
    }

    std::vector<double> Values(bool turned) const
    {
        std::vector<double> values;
        for (const Net::Knob& knob : net.knobs)
            values.push_back(turned ? knob.value : knob.nominal);
        return values;
    }

    static const char* Shade(int level)
    {
        static const char* shades[] = { " ", "░", "▒", "▓", "█" };
        return shades[std::clamp(level, 0, 4)];
    }

    // Vista "pesi": a sinistra i pesi di ogni strato (blu negativi, arancione positivi, più pieno = più grande), a destra
    // quanto sono cambiati nell'ultima epoca (scala logaritmica sul cambiamento più grande visto)
    void Weights(std::vector<std::string>& lines)
    {
        constexpr size_t Cells = 32;
        std::vector<float> weights, hidden;
        net.read(Values(false), weights, hidden);
        lines.push_back(std::string("strato dil. PESI ") + net.name + " (" + Blue + "negativi" + Plain + ", " + Orange + "positivi" + Plain
            + ")" + (graphics ? "  " : "   ") + "CAMBIATI nell'ultima epoca");

        std::vector<float> change;
        for (size_t i = 0; i < previous.size() && i < older.size(); i++)
            change.push_back(std::fabs(previous[i] - older[i]));
        for (float c : change)
            changeScale = std::max(changeScale, c);

        if (graphics)
        {
            WeightMaps(lines, weights, change);
            return;
        }

        for (size_t l = 0; l < net.layers.size(); l++)
        {
            const auto [from, to] = net.layers[l];
            float top = 1e-9f;
            for (size_t i = from; i < to; i++)
                top = std::max(top, std::fabs(weights[i]));

            std::string line = Format("%4zu  %4d  ", l + 1, net.dilations[l]), color;
            for (size_t c = 0; c < Cells; c++)
            {
                float value = 0;    // il più grande (col segno) della cella
                for (size_t i = from + c * (to - from) / Cells; i < from + (c + 1) * (to - from) / Cells; i++)
                    if (std::fabs(weights[i]) > std::fabs(value))
                        value = weights[i];
                const char* tint = value < 0 ? Blue : Orange;
                if (color != tint)
                    line += color = tint;
                line += Shade((int)std::ceil(4 * std::sqrt(std::fabs(value) / top)));
            }
            line += std::string(Plain) + "  ";
            for (size_t c = 0; c < Cells && change.size() >= to; c++)
            {
                float value = 0;
                for (size_t i = from + c * (to - from) / Cells; i < from + (c + 1) * (to - from) / Cells; i++)
                    value = std::max(value, change[i]);
                line += Shade(value > 0 && changeScale > 0 ? 5 + (int)std::floor(std::log2(value / changeScale)) : 0);
            }
            lines.push_back(line);
        }
    }

    // Le due mappe come immagini: 64 caselle per strato
    void WeightMaps(std::vector<std::string>& lines, const std::vector<float>& weights, const std::vector<float>& change)
    {
        constexpr int Columns = 32, Cells = 64, Left = 11;
        const int rows = (int)net.layers.size();
        sixel::Canvas now(Columns * CellWidth, rows * CellHeight), moved(Columns * CellWidth, rows * CellHeight);
        const int cell = now.width / Cells;

        for (int l = 0; l < rows; l++)
        {
            const auto [from, to] = net.layers[l];
            float top = 1e-9f;
            for (size_t i = from; i < to; i++)
                top = std::max(top, std::fabs(weights[i]));
            for (int c = 0; c < Cells; c++)
            {
                float value = 0, most = 0;
                for (size_t i = from + c * (to - from) / Cells; i < from + (c + 1) * (to - from) / Cells; i++)
                {
                    if (std::fabs(weights[i]) > std::fabs(value))
                        value = weights[i];
                    if (i < change.size())
                        most = std::max(most, change[i]);
                }
                now.Rect(c * cell, l * CellHeight + 2, cell, CellHeight - 3,
                    sixel::Ramp(value < 0 ? sixel::BlueRamp : sixel::OrangeRamp, 0.1 + 0.9 * std::sqrt(std::fabs(value) / top)));
                const double t = most > 0 && changeScale > 0 ? 1 + std::log2(most / changeScale) / 7 : 0;
                moved.Rect(c * cell, l * CellHeight + 2, cell, CellHeight - 3, sixel::Ramp(sixel::LightRamp, std::max(t, 0.07)));
            }
        }
        const size_t first = lines.size();
        const std::string left = Place(first, Left, now), right = Place(first, Left + Columns + 2, moved);
        for (int l = 0; l < rows; l++)
            lines.push_back(Format("%4d  %3d  ", l + 1, net.dilations[l]) + left + "  " + right);
    }

    // Vista "manopole e rete": le manopole, l'ipernetwork che ne fa i pesi e quanto ogni strato si sposta dal nominale
    void Knobs(std::vector<std::string>& lines)
    {
        lines.push_back("");
        if (net.knobs.empty())
        {
            lines.push_back("Modello statico: non ci sono manopole.");
            return;
        }
        const size_t shown = std::min<size_t>(net.knobs.size(), 8), first = selected < shown ? 0 : selected + 1 - shown;
        for (size_t k = first; k < first + shown; k++)
        {
            const Net::Knob& knob = net.knobs[k];
            const double where = (knob.value - knob.low) / std::max(knob.high - knob.low, 1e-9);
            if (graphics)
            {
                sixel::Canvas slider(22 * CellWidth, CellHeight);
                const int x = 8 + (int)(where * (slider.width - 17));
                slider.Rect(8, 8, slider.width - 16, 4, sixel::Dim);
                slider.Rect(8, 8, x - 8, 4, sixel::Orange);
                slider.Disc(x, 10, 7, sixel::White);
                slider.Disc(x, 10, 4, k == selected ? sixel::Orange : sixel::Grey);
                const std::string prefix = (k == selected ? "▸ " : "  ") + Format("%-10.10s ", knob.name.c_str());
                lines.push_back(prefix + Place(lines.size(), 13, slider) + Format("  %.4g", knob.value));
                continue;
            }
            const int at = (int)std::lround(20 * where);
            std::string line = (k == selected ? "▸ " : "  ") + Format("%-10.10s ", knob.name.c_str()) + Orange;
            for (int i = 0; i <= 20; i++)
                line += i < at ? "━" : i == at ? "●" : "─";
            lines.push_back(line + Plain + Format("  %.4g", knob.value));
        }

        if (view == 2)
        {
            Waveform(lines);
            return;
        }

        std::vector<float> turned, nominal, hidden, unused;
        net.read(Values(false), nominal, unused);
        net.read(Values(true), turned, hidden);

        if (graphics)
        {
            Network(lines, hidden, nominal, turned);
            return;
        }

        // i segnali che scorrono
        const int phase = (int)(std::chrono::duration<double>(painted.time_since_epoch()).count() * 8) % 4;
        std::string wire;
        for (int i = 0; i < 8; i++)
            wire += (i + 4 - phase) % 4 == 0 ? "•" : "─";

        lines.push_back("");
        std::string line = "  manopole " + wire + "▶ ";
        float top = 1e-9f;
        for (float h : hidden)
            top = std::max(top, std::fabs(h));
        for (size_t i = 0; i < hidden.size() && i < 32; i++)
        {
            const float size = std::fabs(hidden[i]) / top;
            line += std::string(hidden[i] < 0 ? Blue : Orange) + (size > 0.66f ? "●" : size > 0.2f ? "•" : "·") + Plain;
        }
        lines.push_back(line + " " + wire + "▶ " + Format("%zu pesi", net.generated));
        lines.push_back(Format("             ipernetwork: %zu neuroni (rete %s)", hidden.size(), net.name.c_str()));
        lines.push_back("");

        const std::vector<double> moved = Turned() ? Moved(nominal, turned) : Reach(nominal);
        const size_t where = std::max_element(moved.begin(), moved.end()) - moved.begin();
        const double most = moved[where];
        lines.push_back(Caption(most, where));

        static const char* blocks[] = { " ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█" };
        constexpr int Rows = 5;
        for (int row = Rows - 1; row >= 0; row--)
        {
            line = std::string("    ") + (Turned() ? Orange : Grey);
            for (double m : moved)
            {
                const int eighths = most > 0 ? (int)std::lround(8 * Rows * m / most) : 0;
                const char* block = blocks[std::clamp(eighths - 8 * row, 0, 8)];
                line += std::string(block) + block + " ";
            }
            lines.push_back(line + Plain);
        }
        line = "in ─";
        for (size_t l = 0; l < moved.size(); l++)
        {
            const double part = most > 0 ? moved[l] / most : 0;
            line += std::string(part > 0.5 ? Orange : Grey) + (part > 0.66 ? "●" : part > 0.2 ? "•" : "○") + Plain;
            line += (int)(l + 4 - phase) % 4 == 0 ? "•─" : "──";
        }
        lines.push_back(line + "▶ out");
        lines.push_back("    strati 1 … " + Format("%zu", moved.size()));
    }

    // Una sinusoide dentro il modello con le manopole come sono: tre periodi d'ingresso (tratteggiato) e d'uscita
    void Waveform(std::vector<std::string>& lines)
    {
        constexpr int Period = 218, Shown = 3 * Period, Settle = 6346;    // 220 Hz; prima la rete si assesta
        constexpr float Level = 0.2f;
        constexpr double Turn = 6.283185307179586;

        std::vector<double> key = Values(true);
        key.push_back((double)version);
        if (key != waveKey && net.play)
        {
            std::vector<float> weights, hidden, signal(Settle + Shown);
            net.read(Values(true), weights, hidden);
            for (size_t i = 0; i < signal.size(); i++)
                signal[i] = Level * (float)std::sin(Turn * (double)i / Period);
            const std::vector<float> out = net.play(weights, signal);
            waveIn.assign(signal.end() - Shown, signal.end());
            waveOut.assign(out.end() - Shown, out.end());
            if (waveKey.empty() || waveKey.back() != key.back())
                waveScale = 0.25f;    // pesi nuovi: la scala riparte
            waveKey = key;

            // volume e distorsione: fondamentale e armoniche su periodi interi
            double mean = 0, square = 0;
            for (float v : waveOut)
                mean += v / (double)Shown;
            for (float v : waveOut)
                square += (v - mean) * (v - mean) / Shown;
            double first = 0, rest = 0;
            for (int harmonic = 1; harmonic <= 30; harmonic++)
            {
                double re = 0, im = 0;
                for (int i = 0; i < Shown; i++)
                {
                    const double angle = Turn * harmonic * i / Period;
                    re += waveOut[i] * std::cos(angle), im += waveOut[i] * std::sin(angle);
                }
                (harmonic == 1 ? first : rest) += re * re + im * im;
            }
            waveGain = 10 * std::log10(std::max(square, 1e-20) / (Level * Level / 2.0));
            waveDistortion = first > 0 ? 100 * std::sqrt(rest / first) : 0;
            for (float v : waveOut)    // girando le manopole la scala non torna indietro, così il volume si vede
                waveScale = std::max(waveScale, std::fabs(v));
        }

        lines.push_back("");
        lines.push_back(std::string(Grey) + "ingresso ┄┄ sinusoide 220 Hz" + Plain + "    " + Blue + "uscita ── del modello" + Plain);
        if (waveOut.empty())
            return;

        if (graphics)
        {
            constexpr int Columns = 74, Rows = 9;
            sixel::Canvas canvas(Columns * CellWidth, Rows * CellHeight);
            const int middle = canvas.height / 2;
            auto point = [&](float v) { return middle - (int)std::lround(v / waveScale * (middle - 3)); };
            auto column = [&](int i) { return (int)((double)i / (Shown - 1) * (canvas.width - 1)); };
            canvas.Line(0, middle, canvas.width - 1, middle, sixel::Dim);
            for (int i = 1; i < Shown; i++)
                if ((i / 9) % 2 == 0)
                    canvas.Line(column(i - 1), point(waveIn[i - 1]), column(i), point(waveIn[i]), sixel::Grey, 2);
            for (int i = 1; i < Shown; i++)
                canvas.Line(column(i - 1), point(waveOut[i - 1]), column(i), point(waveOut[i]), sixel::Blue, 3);
            const std::string gap = Place(lines.size(), 0, canvas);
            for (int r = 0; r < Rows; r++)
                lines.push_back(gap);
        }
        else
        {
            constexpr int Wide = 72, High = 9;
            std::vector<std::string> rows(High, std::string(Wide, ' '));
            for (int x = 0; x < Wide; x++)
            {
                const int i = x * (Shown - 1) / (Wide - 1);
                auto row = [&](float v) { return std::clamp((int)std::lround((1 - v / waveScale) * (High / 2)), 0, High - 1); };
                rows[row(waveIn[i])][x] = '.';
                rows[row(waveOut[i])][x] = '#';
            }
            for (const std::string& row : rows)
            {
                std::string line;
                for (char c : row)
                    line += c == '#' ? std::string(Blue) + "█" + Plain : c == '.' ? std::string(Grey) + "·" + Plain : std::string(" ");
                lines.push_back(line);
            }
        }
        lines.push_back(Format("volume: %+.1f dB rispetto all'ingresso (in volt)    distorsione: %.1f%%", waveGain, waveDistortion));
    }

    // Quanto si sposta ogni strato rispetto alle manopole nominali
    std::vector<double> Moved(const std::vector<float>& nominal, const std::vector<float>& turned) const
    {
        std::vector<double> moved;
        for (const auto& [from, to] : net.layers)
        {
            double change = 0, size = 0;
            for (size_t i = from; i < to; i++)
            {
                change += (double)(turned[i] - nominal[i]) * (turned[i] - nominal[i]);
                size += (double)nominal[i] * nominal[i];
            }
            moved.push_back(size > 0 ? std::sqrt(change / size) : 0);
        }
        return moved;
    }

    // Con le manopole al nominale non c'è spostamento da mostrare: quanto può spostarsi ogni strato, portando una
    // manopola per volta ai due estremi (per strato il caso più grande)
    std::vector<double> Reach(const std::vector<float>& nominal) const
    {
        std::vector<double> reach(net.layers.size(), 0.0);
        std::vector<float> weights, hidden;
        for (size_t k = 0; k < net.knobs.size(); k++)
            for (double value : { net.knobs[k].low, net.knobs[k].high })
            {
                std::vector<double> values = Values(false);
                values[k] = value;
                net.read(values, weights, hidden);
                const std::vector<double> moved = Moved(nominal, weights);
                for (size_t l = 0; l < reach.size(); l++)
                    reach[l] = std::max(reach[l], moved[l]);
            }
        return reach;
    }

    bool Turned() const
    {
        return std::any_of(net.knobs.begin(), net.knobs.end(), [](const Net::Knob& k) { return k.value != k.nominal; });
    }

    std::string Caption(double most, size_t where) const
    {
        return Turned() ? Format("Spostamento con le manopole come sono adesso: fino al %.0f%% (strato %zu)", 100 * most, where + 1)
            : Format("Quanto OGNI STRATO RISPONDE alle manopole (al massimo %.0f%%, strato %zu)", 100 * most, where + 1);
    }

    // La rete disegnata: manopole -> neuroni dell'ipernetwork -> catena degli strati, e sotto quanto si sposta ognuno
    void Network(std::vector<std::string>& lines, const std::vector<float>& hidden, const std::vector<float>& nominal,
        const std::vector<float>& turned)
    {
        const bool turning = Turned();
        const std::vector<double> moved = turning ? Moved(nominal, turned) : Reach(nominal);
        const size_t where = std::max_element(moved.begin(), moved.end()) - moved.begin();
        const double most = moved[where];
        lines.push_back(Format("ipernetwork: %zu neuroni  →  %zu pesi  →  %zu strati (rete %s)", hidden.size(), net.generated,
            net.layers.size(), net.name.c_str()));

        constexpr int Columns = 74, Rows = 12, High = 150, First = 338, Gap = 17;
        sixel::Canvas canvas(Columns * CellWidth, Rows * CellHeight);
        const double pulse = std::fmod(std::chrono::duration<double>(painted.time_since_epoch()).count() * 0.6, 1.0);
        const double middle = High / 2.0;

        float top = 1e-9f;
        for (float h : hidden)
            top = std::max(top, std::fabs(h));
        const size_t knobs = std::min<size_t>(net.knobs.size(), 8), neurons = std::min<size_t>(hidden.size(), 32);
        auto knobY = [&](size_t k) { return (k + 0.5) * High / knobs; };
        // i neuroni su due file sfalsate
        auto neuronX = [&](size_t i) { return i % 2 ? 188.0 : 160.0; };
        auto neuronY = [&](size_t i) { return 8 + i * (High - 16.0) / std::max<size_t>(neurons - 1, 1); };
        // una scintilla che corre lungo il collegamento
        auto spark = [&](double x0, double y0, double x1, double y1, double offset, int ramp, double strength)
            {
                double x, y;
                sixel::Canvas::At(x0, y0, x1, y1, std::fmod(pulse + offset, 1.0), x, y);
                canvas.Dot(x, y, 1.8, ramp, strength);
            };

        for (size_t k = 0; k < knobs; k++)
            for (size_t i = 0; i < neurons; i++)
                canvas.Curve(24, knobY(k), neuronX(i), neuronY(i), sixel::CyanRamp, k == selected ? 0.32 : 0.14);
        for (size_t i = 0; i < neurons; i++)
        {
            const double size = std::fabs(hidden[i]) / top;
            canvas.Curve(neuronX(i), neuronY(i), 292, middle, hidden[i] < 0 ? sixel::BlueRamp : sixel::AmberRamp, 0.15 + 0.45 * size);
        }
        for (size_t i = 0; i < neurons; i++)
        {
            if (knobs)
                spark(24, knobY(selected % knobs), neuronX(i), neuronY(i), 0.13 * (double)i, sixel::CyanRamp, 0.9);
            if (std::fabs(hidden[i]) > 0.25f * top)
                spark(neuronX(i), neuronY(i), 292, middle, 0.07 * (double)i, sixel::LightRamp, 0.8);
        }
        for (size_t k = 0; k < knobs; k++)
            canvas.Ball(24, knobY(k), 10, k == selected ? sixel::AmberRamp : sixel::CyanRamp, k == selected ? 1.0 : 0.7);
        for (size_t i = 0; i < neurons; i++)
        {
            const double size = std::fabs(hidden[i]) / top;
            canvas.Ball(neuronX(i), neuronY(i), 3.5 + 3.5 * size, hidden[i] < 0 ? sixel::BlueRamp : sixel::AmberRamp, 0.45 + 0.55 * size);
        }
        canvas.Ball(300, middle, 14, sixel::VioletRamp, 0.95);    // i pesi generati

        // gli strati: una colonnina ciascuno coi suoi canali; un'onda li attraversa
        canvas.Curve(314, middle, First + (moved.size() - 1) * Gap, middle, sixel::VioletRamp, 0.35);
        const size_t channels = net.name == "Lite" ? 3 : 8;
        for (size_t l = 0; l < moved.size(); l++)
        {
            const int x = First + (int)l * Gap;
            const double part = most > 0 ? moved[l] / most : 0;
            const double wave = std::max(0.0, 1 - std::fabs(pulse * (moved.size() + 6) - 3 - (double)l) / 3);
            for (size_t c = 0; c < channels; c++)
            {
                const double y = middle + ((double)c - (channels - 1) / 2.0) * 13;
                canvas.Dot(x, y, 3.2 + 1.3 * part, sixel::VioletRamp, 0.3 + 0.5 * part + 0.2 * wave);
                if (wave > 0.2)
                    canvas.Dot(x, y, 1.5, sixel::LightRamp, wave);
            }
        }

        // sotto gli strati una curva luminosa, un punto per strato, con la sfumatura che svanisce verso il basso
        const int base = canvas.height - 3, tall = base - High - 10, ramp = turning ? sixel::AmberRamp : sixel::VioletRamp;
        std::vector<double> ys;
        for (double m : moved)
            ys.push_back(base - (most > 0 ? m / most * tall : 0.0));
        const int count = (int)ys.size(), end = First + (count - 1) * Gap;
        auto at = [&](int x)    // Catmull-Rom fra gli strati
            {
                const int i = std::min((x - First) / Gap, count - 2);
                const double t = (double)(x - First - i * Gap) / Gap;
                const double a = ys[std::max(i - 1, 0)], b = ys[i], c = ys[i + 1], d = ys[std::min(i + 2, count - 1)];
                const double y = 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t * t * t);
                return std::clamp(y, (double)(base - tall), (double)base);
            };
        if (count > 1)
        {
            for (int x = First; x <= end; x++)
                for (int y = (int)std::ceil(at(x)); y <= base; y++)
                    canvas.Glow(x, y, ramp, 0.42 - 0.36 * (y - at(x)) / std::max(base - at(x), 1.0));
            for (const auto& [radius, strength] : { std::pair{ 3.5, 0.3 }, std::pair{ 1.2, 1.0 } })
                for (int x = First; x <= end; x++)
                {
                    const double y0 = at(x), y1 = at(std::min(x + 1, end));
                    const int steps = (int)std::fabs(y1 - y0) + 1;
                    for (int i = 0; i < steps; i++)
                        canvas.Dot(x + (double)i / steps, y0 + (y1 - y0) * i / steps, radius, ramp, strength);
                }
        }
        for (int l = 0; l < count; l++)
            canvas.Ball(First + l * Gap, ys[l], 3.5, ramp, 1.0);
        canvas.Rect(First - 7, base + 1, count * Gap, 1, sixel::Dark);

        const std::string gap = Place(lines.size(), 0, canvas);
        for (int r = 0; r < Rows; r++)
            lines.push_back(gap);
        lines.push_back(Caption(most, where));
    }

    static constexpr size_t Columns = 60;

    template <typename... Args>
    static std::string Format(const char* format, Args... args)
    {
        char buffer[200];
        std::snprintf(buffer, sizeof(buffer), format, args...);
        return buffer;
    }

    static std::string Bar(double fraction, size_t width)
    {
        const size_t filled = (size_t)(std::clamp(fraction, 0.0, 1.0) * width);
        std::string bar;
        for (size_t i = 0; i < width; i++)
            bar += i < filled ? "█" : "░";
        return bar;
    }

    static std::string Time(double seconds)
    {
        const size_t s = (size_t)(seconds + 0.5);
        return s >= 3600 ? Format("%zuh%02zum", s / 3600, s / 60 % 60) : Format("%zum%02zus", s / 60, s % 60);
    }

    // ESR di adesso e migliore, poi la curva di tutte le epoche (scala logaritmica: più bassa = meglio)
    static void Curve(std::vector<std::string>& lines, const Width& width, const char* name, const char* color)
    {
        if (!width.active)
            return;
        const std::string title = std::string(color) + name + "\x1b[0m";
        if (width.history.empty())
        {
            lines.push_back(title + "  ESR -  (arriva a fine epoca)");
            lines.push_back("");
            return;
        }
        std::string line = title + Format("  ESR %.5f", width.history.back());
        if (width.bestEpoch)
            line += Format("   migliore %.5f all'epoca %zu", width.best, width.bestEpoch);
        lines.push_back(line);

        const size_t count = width.history.size(), columns = std::min(count, Columns);
        std::vector<double> values;
        for (size_t c = 0; c < columns; c++)
        {
            double low = INFINITY;
            for (size_t i = c * count / columns; i < (c + 1) * count / columns; i++)
                low = std::min(low, width.history[i]);
            values.push_back(std::log(std::max(low, 1e-9)));
        }
        const auto [lo, hi] = std::minmax_element(values.begin(), values.end());
        static const char* blocks[] = { "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█" };
        std::string curve = std::string("      ") + color;
        for (double v : values)
            curve += blocks[*hi > *lo && std::isfinite(v) ? (size_t)std::lround(7 * (v - *lo) / (*hi - *lo)) : 0];
        lines.push_back(curve + "\x1b[0m");
    }

    // Il razzo in pixel art (due pixel per carattere, uno sopra l'altro, coi mezzi blocchi): vola verso destra in una
    // fascia vuota, ondeggiando; più it/s, più va veloce. In pausa sta fermo a motore spento
    void Sky(std::vector<std::string>& lines, const State& state)
    {
        Advance(state);

        // una lettera e' un colore, '.' vuoto; le prime 5 colonne sono per la fiamma
        static const char* rocket[10] = {
            "........BBBB..........",
            ".......BBBBBB.........",
            ".....GWWWWWWWWWBB.....",
            ".....GWWWWKKWWWBBBB...",
            ".....GWWWKCCKWWBBBBBB.",
            ".....GWWWKCCKWWBBBBBB.",
            ".....GWWWWKKWWWBBBB...",
            ".....GGGGGGGGGGBB.....",
            ".......BBBBBB.........",
            "........BBBB..........",
        };
        static const char* flames[2][4] = { { ".OOY.", "OOYYY", "OOYYY", ".OOY." }, { "..OY.", ".OOYY", "OOOYY", "..OY." } };
        auto colour = [](char c)
            {
                switch (c)
                {
                case 'W': return 255;    // scafo
                case 'G': return 247;    // ombra
                case 'B': return 33;     // punta e alette
                case 'K': return 240;    // cornice
                case 'C': return 117;    // oblo'
                case 'O': return 208;
                case 'Y': return 220;
                case 's': return 242;    // stella
                default: return 0;
                }
            };

        constexpr int Rows = 6, High = 2 * Rows, Wide = (int)Columns + 12, Length = 22;
        char pixels[High][Wide];
        std::fill(&pixels[0][0], &pixels[0][0] + High * Wide, '.');
        for (int row = 0; row < High; row++)
            for (int column = 0; column < Wide; column++)
                if (((column + (int)(flown / 4)) * 7 + row * 29) % 131 == 0)    // stelle che scorrono piano all'indietro
                    pixels[row][column] = 's';

        const int x = (int)std::fmod(flown, Wide + Length) - Length;
        const int y = (int)std::lround(1 + std::sin(clock * 2));    // su e giu' di un pixel, mezzo carattere
        const int frame = (int)(clock * 8) & 1;
        for (int row = 0; row < 10; row++)
            for (int column = 0; column < Length; column++)
            {
                char c = rocket[row][column];
                if (column < 5 && row >= 3 && row < 7 && !state.paused)
                    c = flames[frame][row - 3][column];
                if (c != '.' && x + column >= 0 && x + column < Wide)
                    pixels[y + row][x + column] = c;
            }

        for (int row = 0; row < Rows; row++)
        {
            std::string line, set;
            for (int column = 0; column < Wide; column++)
            {
                const int top = colour(pixels[2 * row][column]), bottom = colour(pixels[2 * row + 1][column]);
                std::string style = "\x1b[0m";
                const char* glyph = " ";
                if (top && bottom)
                    style = Format("\x1b[38;5;%d;48;5;%dm", top, bottom), glyph = "▀";
                else if (top || bottom)
                    style = Format("\x1b[0;38;5;%dm", top ? top : bottom), glyph = top ? "▀" : "▄";
                if (style != set)
                    line += set = style;
                line += glyph;
            }
            lines.push_back(line + "\x1b[0m");
        }
    }

    static constexpr int Views = 4;
    State last;
    size_t version = 0;
    std::vector<double> waveKey;
    std::vector<float> waveIn, waveOut;
    float waveScale = 0.25f;
    double waveGain = 0, waveDistortion = 0;
    bool graphics = false;
    sixel::Palette palette{};
    std::vector<Picture> pictures;
    std::vector<std::string> shown, shownPictures;
    std::string shownLayout;
    int view = 0;
    bool details = false;
    size_t selected = 0;
    std::vector<float> previous, older;
    float changeScale = 0;
    std::chrono::steady_clock::time_point painted{};
    std::chrono::steady_clock::time_point moved = std::chrono::steady_clock::now();
    double flown = 0, clock = 0;
    bool active = false, keys = false;
    size_t drawn = 0;
#ifndef _WIN32
    termios before{};
#endif
};
}

// SPDX-License-Identifier: GPL-3.0-only
// Schermata dell'addestramento nel terminale: barre, velocità, ESR con la curva, pausa e stop da tastiera. Solo quando
// l'uscita è un terminale (con lo studio e in cloud va in un file: restano le righe di sempre). PNAM_SCHERMATA=0 la spegne,
// PNAM_SCHERMATA=1 la accende comunque. Full in blu, Lite in arancione, sempre con il nome accanto. Dove il terminale
// disegna le immagini sixel (Windows Terminal, xterm, foot...) barre, curve, mappe e razzo sono immagini, altrove
// caratteri; PNAM_SIXEL=0/1 sceglie, PNAM_VISTA=0/1/2 la vista di partenza.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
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
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#endif

#include "sixel.h"

namespace pnam
{
// Disegno e tastiera stanno su un filo loro, così l'addestramento non si ferma a fare immagini: gli lascia lo stato
// (Draw, Update) e una copia dei pesi (Tick), e non aspetta mai un disegno in corso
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
        // aggiorna la copia dei pesi che il disegno legge (la chiama il filo dell'addestramento)
        std::function<void()> sync;
    };

    Width full, lite;
    std::vector<std::string> info;    // per il pannello di [i]
    Net net;

    // A fine epoca: i pesi a manopole nominali, per vedere quanto sono cambiati nell'ultima
    void Snapshot()
    {
        if (!active || !net.read)
            return;
        const auto lock = Lock();
        if (net.sync)
            net.sync();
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
        Close();
#ifndef _WIN32
        if (keys)
            tcsetattr(STDIN_FILENO, TCSANOW, &before);
#endif
    }

    Screen(const Screen&) = delete;
    Screen& operator=(const Screen&) = delete;

    explicit operator bool() const { return active; }

    // Da tenere mentre si cambiano le curve o le righe di info
    std::unique_lock<std::recursive_mutex> Lock() { return std::unique_lock<std::recursive_mutex>(mutex); }

    // 'p' o 'q' se premuti, oppure 0 (V, i e le frecce li tratta il disegno)
    char Key() { return pending.exchange(0); }

    // A ogni passo: ogni tanto passa i pesi di adesso al disegno, senza aspettare
    void Tick()
    {
        if (!active || !net.sync || std::chrono::steady_clock::now() - synced < std::chrono::milliseconds(150))
            return;
        const std::unique_lock<std::recursive_mutex> lock(mutex, std::try_to_lock);
        if (lock)
            net.sync(), synced = std::chrono::steady_clock::now();
    }

    // Avanzamento nuovo, senza aspettare: se il disegno è occupato arriva al giro dopo
    void Update(const State& state)
    {
        const std::unique_lock<std::recursive_mutex> lock(mutex, std::try_to_lock);
        if (lock)
            last = state;
    }

    // Stato che va visto subito (inizio e fine epoca, pausa); la prima volta fa partire il disegno
    void Draw(const State& state)
    {
        if (!active)
            return;
        {
            const auto lock = Lock();
            last = state;
            dirty = true;
        }
        if (!painter.joinable())
        {
            running = true;
            painter = std::thread([this] { Run(); });
        }
    }

    // Ferma il disegno e lascia l'ultima schermata; dopo si può scrivere normalmente
    void Close()
    {
        if (!painter.joinable())
            return;
        running = false;
        painter.join();
        closing = true;
        Write(Compose(last));
    }

private:
    void Run()
    {
        while (running)
        {
            std::string out;
            {
                const auto lock = Lock();
                if (keys && Keys())
                    dirty = true;
                // ogni vista ha il suo ritmo: la forma d'onda costa e cambia piano
                const auto every = std::chrono::milliseconds(
                    details && std::chrono::steady_clock::now() - opened < std::chrono::duration<double>(Opening + 0.05) ? 30
                    : !graphics || !view || view == 3 ? 120 : 160);
                if (dirty || std::chrono::steady_clock::now() - painted >= every)
                    out = Compose(last), dirty = false;
            }
            Write(out);    // fuori dal lucchetto: il terminale può metterci un po'
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }

    static void Write(const std::string& text)
    {
        std::fwrite(text.data(), 1, text.size(), stdout);
        std::fflush(stdout);
    }

    // I tasti in attesa; vero se cambia quello che si vede
    bool Keys()
    {
        bool changed = false;
        for (int c = Read(); c; c = Read())
        {
            if (c == 'p' || c == 'P')
                pending = 'p';
            else if (c == 'q' || c == 'Q')
                pending = 'q';
            else if (c == 'i' || c == 'I')
                details = !details, opened = std::chrono::steady_clock::now(), changed = true;
            else if ((c == 'v' || c == 'V') && net.read)
                view = details ? view : (view + 1) % Views, details = false, changed = true;
            else if (view >= 3 && !net.knobs.empty() && c >= Up)
            {
                // nella vista del suono le manopole stanno in fila: le frecce si scambiano
                if (view == 3 && graphics)
                    c = c == Left ? Up : c == Right ? Down : c == Up ? Right : Left;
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
        return changed;
    }

    // La schermata di adesso, come testo da mandare al terminale
    std::string Compose(const State& state)
    {
        painted = std::chrono::steady_clock::now();
        for (int side = 0; side < 2; side++)
        {
            const size_t epoch = (side ? full : lite).bestEpoch;
            if (bestSeen[side] && epoch != bestSeen[side])
                born[side] = painted;
            bestSeen[side] = epoch;
        }
        std::vector<std::string> lines;
        pictures.clear();
        Top(lines, state);
        const size_t top = pictures.size();
        if (details && !frozen.empty())
        {
            lines.insert(lines.end(), frozen.begin(), frozen.end());
            pictures.insert(pictures.end(), frozenPictures.begin(), frozenPictures.end());
        }
        else if (view <= 2 && view)
            Weights(lines);
        else if (view >= 3)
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
        while (lines.size() < TopRows + Body())
            lines.push_back("");
        frozen.assign(lines.begin() + TopRows, lines.end());
        frozenPictures.assign(pictures.begin() + top, pictures.end());
        // i tasti in fondo alla finestra (l'ultima riga resta al cursore). Nell'ultima schermata no: sotto va il resoconto
        while (!closing && lines.size() + 2 < Height())
            lines.push_back("");
        Footer(lines, state);
        std::string text = Show(lines);
        if (details)
            text += Popup(state, lines.size());
        return text;
    }

    static constexpr int Up = 1000, Down = 1001, Left = 1002, Right = 1003;
    static constexpr const char* Blue = "\x1b[38;5;39m";
    static constexpr const char* Orange = "\x1b[38;5;208m";
    static constexpr const char* Grey = "\x1b[38;5;245m";
    static constexpr const char* Amber = "\x1b[38;5;215m";
    static constexpr const char* Violet = "\x1b[38;5;141m";
    static constexpr const char* Plain = "\x1b[0m";

    static constexpr size_t TopRows = 4;
    static constexpr double Opening = 0.3;    // secondi per aprire le info

    // Righe fra testata e tasti, uguali per tutte le viste: quelle della vista rete (a caratteri, quelle della mappa)
    size_t Body() const
    {
        const size_t body = std::min<size_t>(net.knobs.size(), 8) + 15;
        return graphics ? body : std::max<size_t>(body, 24);
    }

    // Le righe della finestra del terminale (0 se non c'è, p.es. con l'uscita su file)
    static size_t Height()
    {
#ifdef _WIN32
        CONSOLE_SCREEN_BUFFER_INFO window;
        return GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &window)
            ? (size_t)(window.srWindow.Bottom - window.srWindow.Top + 1) : 0;
#else
        winsize window{};
        return ioctl(STDOUT_FILENO, TIOCGWINSZ, &window) == 0 ? window.ws_row : 0;
#endif
    }

    // La testata di tutte le viste: le linguette, le due barre, velocità, tempo ed ESR
    void Top(std::vector<std::string>& lines, const State& state)
    {
        static const char* names[Views] = { "avanzamento", "pesi", "mappa", "manopole", "rete" };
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
    // Il riquadro delle info, sopra la vista ferma: si apre da metà schermo verso l'alto e verso il basso
    std::string Popup(const State& state, size_t total) const
    {
        constexpr size_t Wide = 72, Column = 1;
        std::vector<std::string> rows = { "" };
        rows.insert(rows.end(), info.begin(), info.end());
        rows.push_back(Format("passo %zu di %zu nell'epoca", state.step, state.steps));
        rows.push_back(std::string("grafica: ") + (graphics ? "sixel" : "a caratteri"));
        rows.push_back("");

        const size_t body = total - TopRows - 1, full = std::min(rows.size() + 2, body);
        const double age = std::chrono::duration<double>(painted - opened).count() / Opening;
        const double grown = 1 - (1 - std::min(age, 1.0)) * (1 - std::min(age, 1.0));
        const size_t high = std::clamp((size_t)std::lround(full * grown), (size_t)2, full);
        const size_t first = TopRows + (body - high) / 2;

        auto edge = [&](const char* left, const char* title, size_t used, const char* right)
        {
            std::string line = std::string(left) + title;
            for (size_t i = used; i < Wide - 2; i++)
                line += "─";
            return line + right;
        };
        std::string text;
        for (size_t r = 0; r < high; r++)
        {
            std::string line;
            if (r == 0)
                line = std::string(Violet) + edge("╭", "─ info ", 7, "╮") + Plain;
            else if (r == high - 1)
                line = std::string(Violet) + edge("╰", "", 0, "╯") + Plain;
            else
            {
                const std::string& source = r - 1 < rows.size() ? rows[r - 1] : rows.back();
                size_t end = 0, count = 0;    // tagliata a misura, contando i caratteri e non i byte
                while (end < source.size() && count < Wide - 4)
                {
                    end++;
                    while (end < source.size() && ((unsigned char)source[end] & 0xC0) == 0x80)
                        end++;
                    count++;
                }
                line = std::string(Violet) + "│" + Plain + " " + source.substr(0, end) + std::string(Wide - 3 - count, ' ') + Violet
                    + "│" + Plain;
            }
            text += "\x1b" "7" + Format("\x1b[%zuF", total - first - r) + Format("\x1b[%zuC", Column) + line + "\x1b" "8";
        }
        return text;
    }

    void Footer(std::vector<std::string>& lines, const State& state)
    {
        std::string help = state.watching ? (state.note.empty() ? std::string() : state.note + "   ") + "[q] chiudi la vista"
            : state.paused ? "IN PAUSA   [p] riprendi   [q] ferma" : "[p] pausa   [q] ferma";
        if (net.read)
            help += "   [v] vista";
        help += "   [i] info";
        if (view >= 3 && !details)
            help += view == 3 && graphics ? "   [←→] manopola  [↑↓] gira" : "   [↑↓] manopola  [←→] gira";
        lines.push_back(keys ? help : "");
    }

    // Riscrive sul posto: le righe cambiate e le immagini cambiate. Se cambia la disposizione, tutto
    std::string Show(const std::vector<std::string>& lines)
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
        return text;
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
            if (!details && !last.paused)
            {
                const double pulse = std::fmod(std::chrono::duration<double>(painted.time_since_epoch()).count() * 0.7, 1.0);
                canvas.Dot(left + pulse * (head - left), middle, 1.8, sixel::LightRamp, 0.9);
            }
        }
        canvas.Ball(head, middle, 6, ramp, 1.0);
        return Place(line, column, canvas);
    }

    // ESR di adesso e migliore, poi il grafico di tutte le epoche: Full blu, Lite arancione
    void Chart(std::vector<std::string>& lines)
    {
        double low = INFINITY, high = 0;
        for (const Width* width : { &full, &lite })
        {
            if (!width->active)
                continue;
            const bool isFull = width == &full;
            std::string line = std::string(isFull ? Blue : Orange) + (isFull ? "Full ───" : "Lite ───") + Plain;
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

        constexpr int Left = 8, Columns = 64, Rocket = 4;
        const size_t used = lines.size() - TopRows + Rocket;
        const int Rows = (int)std::max<size_t>(Body() > used ? Body() - used : 0, 7);
        sixel::Canvas canvas(Columns * CellWidth, Rows * CellHeight);
        // il cielo dietro: stelle ferme che brillano, più fioche di quelle del razzo; grafico e curve stanno sopra
        const double clock = std::chrono::duration<double>(painted.time_since_epoch()).count();
        for (int i = 0; i < 56; i++)
        {
            const int x = 6 + (i * 241 + i * i * 17) % (canvas.width - 12), y = 6 + (i * 97 + i * i * 5) % (canvas.height - 12);
            const double shine = 0.5 + 0.5 * std::sin(clock * (1.3 + i % 5 * 0.5) + i * 2.4);
            if (i % 11 == 4)
            {
                const int ray = 1 + (int)std::lround(3 * shine);
                canvas.Rect(x - ray, y, 2 * ray + 1, 1, sixel::Ramp(sixel::LightRamp, 0.2 + 0.35 * shine));
                canvas.Rect(x, y - ray, 1, 2 * ray + 1, sixel::Ramp(sixel::LightRamp, 0.2 + 0.35 * shine));
                canvas.Dot(x, y, 1.4, sixel::LightRamp, 0.35 + 0.4 * shine);
            }
            else
                canvas.Rect(x, y, 1 + i % 2, 1 + i % 2, sixel::Ramp(sixel::LightRamp, 0.15 + 0.35 * shine));
        }
        canvas.Line(0, 0, 0, canvas.height - 1, sixel::Dark);
        canvas.Line(0, canvas.height - 1, canvas.width - 1, canvas.height - 1, sixel::Dark);
        if (high > 0)
        {
            const double bottom = std::log(low * 0.9), top = std::log(std::max(high * 1.1, low * 2));
            auto row = [&](double v) { return (int)((top - std::log(v)) / (top - bottom) * (canvas.height - 36)) + 16; };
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
                    xs.push_back(4 + (count > 1 ? (double)i / (count - 1) * (canvas.width - 30) : 0));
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
                        canvas.Dot(sx, sy, 1.1, isFull ? sixel::BlueRamp : sixel::OrangeRamp, 1.0);
                    }
                    px = x, py = y;
                }
                const size_t best = width->bestEpoch ? width->bestEpoch - 1 : 0;
                if (best < count)
                    canvas.Dot(xs[best], ys[best], 4.5, sixel::LightRamp, 1.0),
                    canvas.Dot(xs[best], ys[best], 2.2, isFull ? sixel::BlueRamp : sixel::OrangeRamp, 1.0);
                if (best < count)
                    Burst(canvas, xs[best], ys[best], isFull ? sixel::BlueRamp : sixel::OrangeRamp, born[isFull ? 1 : 0]);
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

    // L'esplosione in pixel art sul punto di un nuovo migliore, nel colore della sua curva (Full o Lite): prima la
    // stella che scoppia, poi l'anello a blocchi che si allarga
    void Burst(sixel::Canvas& canvas, double x, double y, int ramp, std::chrono::steady_clock::time_point when) const
    {
        constexpr int Block = 4;
        const double age = std::chrono::duration<double>(painted - when).count() / 2.0;
        if (when == std::chrono::steady_clock::time_point{} || age >= 1)
            return;
        const int cx = (int)x - Block / 2, cy = (int)y - Block / 2;
        auto block = [&](int i, int j, int colour, int level)
        {
            canvas.Rect(cx + i * Block, cy + j * Block, Block, Block, (uint8_t)(colour + std::clamp(level, 1, 15)));
        };

        if (age < 0.5)    // la stella: i raggi escono e poi si staccano dal centro
        {
            const double t = age / 0.5;
            const int tip = 1 + (int)std::lround(6 * std::min(t * 1.6, 1.0)), from = (int)(tip * std::max(t - 0.35, 0.0) * 1.5);
            for (int r = from; r <= tip; r++)
            {
                const bool inner = r < (from + tip) / 2;
                const int colour = inner && t < 0.6 ? sixel::LightRamp : ramp;
                for (const int side : { -1, 1 })
                {
                    block(side * r, 0, colour, 15), block(0, side * r, colour, 15);
                    if (r <= tip * 2 / 3)    // le diagonali piu' corte
                        block(side * r, r, ramp, 13), block(side * r, -r, ramp, 13);
                }
            }
        }
        if (age > 0.25)    // l'anello: blocchi su un cerchio sempre più largo, che si diradano e si spengono
        {
            const double t = (age - 0.25) / 0.75, radius = 3 + 5.5 * (1 - (1 - t) * (1 - t));
            const int reach = (int)radius + 1, level = 15 - (int)(9 * t);
            for (int j = -reach; j <= reach; j++)
                for (int i = -reach; i <= reach; i++)
                    if (std::fabs(std::hypot(i, j) - radius) < 0.5 && (t < 0.55 || (i + j) % 2 == 0))
                        block(i, j, ramp, level);
        }
        if (age < 0.6)
            for (int j = -1; j <= 1; j++)
                for (int i = -1; i <= 1; i++)
                    if (age < 0.3 || (i == 0 || j == 0))
                        block(i, j, sixel::LightRamp, 15);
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

        std::vector<float> change;
        for (size_t i = 0; i < previous.size() && i < older.size(); i++)
            change.push_back(std::fabs(previous[i] - older[i]));
        for (float c : change)
            changeScale = std::max(changeScale, c);
        // "cambiati di più": oltre questa soglia sta il 10% che si è mosso di più nell'ultima epoca. Misurata sul cambiamento
        // più grande di sempre (changeScale) dopo le prime epoche non ci arriverebbe più nessuno
        changedMost = 0;
        if (!change.empty())
        {
            std::vector<float> sorted = change;
            const auto tenth = sorted.begin() + sorted.size() * 9 / 10;
            std::nth_element(sorted.begin(), tenth, sorted.end());
            changedMost = *tenth;
        }

        if (graphics)
        {
            view == 1 ? WeightNet(lines, weights, change) : WeightMap(lines, weights, change);
            return;
        }
        lines.push_back(std::string("strato dil. PESI ") + net.name + " (" + Blue + "negativi" + Plain + ", " + Orange + "positivi" + Plain
            + ")   CAMBIATI nell'ultima epoca");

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

    // La mappa di tutti i pesi come montagne: un profilo per strato, uno davanti all'altro, con i pesi positivi in su
    // (ambra) e i negativi in giù (blu). Un riflettore scende dallo strato 1 al 23; dove i pesi sono cambiati nell'ultima
    // epoca il profilo è bianco
    void WeightMap(std::vector<std::string>& lines, const std::vector<float>& weights, const std::vector<float>& change)
    {
        constexpr int Columns = 63, Left = 11, Points = 40;
        const int layers = (int)net.layers.size(), rows = (int)Body() - 1;
        sixel::Canvas canvas(Columns * CellWidth, rows * CellHeight);
        const double now = std::chrono::duration<double>(painted.time_since_epoch()).count();
        constexpr double Peak = 19;
        const double step = (canvas.height - Peak - 12.0) / std::max(layers - 1, 1);
        const double spot = std::fmod(now * 7, layers + 6.0) - 3;    // lo strato illuminato

        for (int l = 0; l < layers; l++)
        {
            const auto [from, to] = net.layers[l];
            float value[Points] = {}, moved[Points] = {}, top = 1e-9f;
            for (int c = 0; c < Points; c++)
                for (size_t i = from + c * (to - from) / Points; i < from + (c + 1) * (to - from) / Points; i++)
                {
                    if (std::fabs(weights[i]) > std::fabs(value[c]))    // il piu' grande, col segno
                        value[c] = weights[i];
                    if (i < change.size())
                        moved[c] = std::max(moved[c], change[i]);
                    top = std::max(top, std::fabs(weights[i]));
                }
            const double base = Peak + 4 + l * step;
            const double light = std::max(0.0, 1 - std::fabs(l - spot) / 2.5), depth = (double)l / layers;    // dietro piu' scuri
            double before = base;
            for (int x = 0; x < canvas.width; x++)
            {
                const double at = (double)x / (canvas.width - 1) * (Points - 1);
                const int i = std::min((int)at, Points - 2);
                const double blend = (1 - std::cos((at - i) * 3.141592653589793)) / 2;
                const double v = value[i] + (value[i + 1] - value[i]) * blend;
                const double y = base - (v < 0 ? -1 : 1) * std::pow(std::fabs(v) / top, 0.85) * Peak;
                const int ramp = v < 0 ? sixel::BlueRamp : sixel::AmberRamp;
                // il riempimento copre i profili dietro
                for (int j = (int)std::min(y, base); j <= (int)std::max(y, base); j++)
                    canvas.Set(x, j, (uint8_t)(ramp + 2 + (int)(3 * depth + 5 * light)));

                const float most = moved[(int)std::lround(at)];
                const bool changed = most > 0 && most > changedMost;
                const int line = changed ? sixel::LightRamp : ramp;
                const int level = changed ? 11 + (int)std::lround(4 * std::sin(now * 4 + l * 0.5))
                    : std::min(15, 6 + (int)(6 * depth + 8 * light));
                const int lines_ = (int)std::fabs(y - before) + 1;
                for (int k = 1; k <= lines_; k++)
                    canvas.Set(x, (int)std::lround(before + (y - before) * k / lines_), (uint8_t)(line + level));
                if (light > 0.5)
                    canvas.Set(x, (int)std::lround(y) - 1, (uint8_t)(line + level));
                before = y;
            }
        }

        lines.push_back(std::string("Pesi ") + net.name + ": " + Amber + "positivi in su" + Plain + ", " + Blue + "negativi in giù" + Plain
            + "  ·  in bianco i più cambiati");
        const std::string gap = Place(lines.size(), Left, canvas);
        for (int r = 0; r < rows; r++)
        {
            const std::string label = r == 0 ? "strato  1  " : r == rows - 1 ? Format("strato %2d  ", layers) : std::string(Left, ' ');
            lines.push_back(label + gap);
        }
    }

    // I pesi come rete: una colonnina per strato coi suoi canali, e fra uno strato e il successivo i pesi veri della
    // convoluzione 1x1 (ambra positivi, blu negativi). Si disegnano i più forti; quelli cambiati nell'ultima epoca lampeggiano
    void WeightNet(std::vector<std::string>& lines, const std::vector<float>& weights, const std::vector<float>& change)
    {
        constexpr int Columns = 74, Gap = 32, First = 18;
        const int layers = (int)net.layers.size(), channels = net.name == "Lite" ? 3 : 8, rows = (int)Body() - 1;
        sixel::Canvas canvas(Columns * CellWidth, rows * CellHeight);
        const double now = std::chrono::duration<double>(painted.time_since_epoch()).count();
        const double step = (canvas.height - 24.0) / std::max(channels - 1, 1);
        auto x = [&](int l) { return First + l * Gap; };
        auto y = [&](int c) { return 12 + c * step; };

        struct Link { int layer, from, to; float value, flash; };
        std::vector<Link> links;
        for (int l = 0; l + 1 < layers; l++)
        {
            const auto [begin, end] = net.layers[l];
            // nello strato: convoluzione, i suoi bias, ingresso delle condizioni, poi la 1x1 (uscita, ingresso)
            const size_t mix = end - channels - (size_t)channels * channels;
            std::vector<Link> gap;
            float top = 1e-9f;
            for (int to = 0; to < channels; to++)
                for (int from = 0; from < channels; from++)
                {
                    const size_t at = mix + (size_t)to * channels + from;
                    const bool moved = at < change.size() && change[at] > 0 && change[at] > changedMost;
                    gap.push_back({ l, from, to, weights[at], moved ? 1.0f : 0.0f });
                    top = std::max(top, std::fabs(weights[at]));
                }
            std::sort(gap.begin(), gap.end(), [](const Link& a, const Link& b) { return std::fabs(a.value) > std::fabs(b.value); });
            gap.resize(std::min<size_t>(gap.size(), channels * 2));
            for (Link& link : gap)
                link.value /= top;
            links.insert(links.end(), gap.begin(), gap.end());
        }

        for (size_t i = links.size(); i-- > 0;)    // le forti sopra
        {
            const Link& k = links[i];
            const double size = std::fabs(k.value);
            canvas.Curve(x(k.layer), y(k.from), x(k.layer + 1), y(k.to), k.value < 0 ? sixel::BlueRamp : sixel::AmberRamp,
                0.14 + 0.6 * size * size);
        }
        for (size_t i = 0; i < links.size(); i++)
        {
            const Link& k = links[i];
            const double beat = std::fmod(now * 0.8 + 0.37 * (double)i, 1.0);
            // lampo bianco sui collegamenti cambiati; una scintilla corre su quelli cambiati o fortissimi
            const double flash = std::max(0.0, (k.flash - 0.55) / 0.45) * std::max(0.0, std::sin(now * 5 + (double)i));
            if (flash > 0.15)
                canvas.Curve(x(k.layer), y(k.from), x(k.layer + 1), y(k.to), sixel::LightRamp, 0.75 * flash);
            if ((k.flash > 0.65 && i % 3 == 0) || (std::fabs(k.value) > 0.98 && i % 2 == 0))
            {
                double px, py;
                sixel::Canvas::At(x(k.layer), y(k.from), x(k.layer + 1), y(k.to), beat, px, py);
                canvas.Dot(px, py, 1.7, sixel::LightRamp, 0.95);
            }
        }

        // i pallini: più grandi se la convoluzione di quel canale pesa di più
        for (int l = 0; l < layers; l++)
        {
            const auto [begin, end] = net.layers[l];
            const size_t each = (end - begin - 3 * (size_t)channels - (size_t)channels * channels) / channels;
            std::vector<double> energy(channels, 0.0);
            double top = 1e-12;
            for (int c = 0; c < channels; c++)
            {
                for (size_t i = begin + c * each; i < begin + (c + 1) * each; i++)
                    energy[c] += (double)weights[i] * weights[i];
                top = std::max(top, energy[c]);
            }
            for (int c = 0; c < channels; c++)
            {
                const double size = std::sqrt(energy[c] / top);
                canvas.Ball(x(l), y(c), 2.5 + 3.5 * size, sixel::VioletRamp, 0.45 + 0.55 * size);
            }
        }

        lines.push_back(std::string("Rete ") + net.name + ": " + Amber + "positivi" + Plain + ", " + Blue + "negativi" + Plain
            + "  ·  lampo bianco = i più cambiati");
        const std::string gap = Place(lines.size(), 0, canvas);
        for (int r = 0; r < rows; r++)
            lines.push_back(gap);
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
        if (view == 3 && graphics)
        {
            Dials(lines, first, shown);
            Waveform(lines);
            return;
        }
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

        if (view == 3)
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

    // Le manopole come sul pedale, sei per fila: l'arco acceso dice quanto sono girate, sotto nome e valore
    void Dials(std::vector<std::string>& lines, size_t first, size_t shown)
    {
        constexpr int Cell = 12, PerRow = 6;
        for (size_t start = 0; start < shown; start += PerRow)
        {
            const size_t count = std::min<size_t>(PerRow, shown - start);
            sixel::Canvas canvas(PerRow * Cell * CellWidth, 3 * CellHeight);
            std::string names;
            for (size_t i = 0; i < count; i++)
            {
                const size_t k = first + start + i;
                const Net::Knob& knob = net.knobs[k];
                const bool mine = k == selected;
                const int ramp = mine ? sixel::AmberRamp : sixel::CyanRamp;
                const double where = std::clamp((knob.value - knob.low) / std::max(knob.high - knob.low, 1e-9), 0.0, 1.0);
                const double cx = (i + 0.5) * Cell * CellWidth, cy = 31;
                auto at = [&](double part, double r, double& x, double& y)
                {
                    const double angle = (225 - 270 * part) * 3.141592653589793 / 180;
                    x = cx + r * std::cos(angle), y = cy - r * std::sin(angle);
                };
                double x, y;
                for (int step = 0; step <= 90; step++)    // l'arco: spento fino in fondo, acceso fino al valore
                {
                    const double part = step / 90.0;
                    at(part, 26, x, y);
                    canvas.Dot(x, y, 2.0, ramp, part <= where ? 1.0 : 0.22);
                }
                if (mine)
                    canvas.Dot(cx, cy, 24, ramp, 0.16);
                canvas.Dot(cx, cy, 19, sixel::LightRamp, 0.28);
                canvas.Dot(cx, cy, 16, sixel::LightRamp, 0.16);
                for (int step = 5; step <= 17; step++)    // la tacca
                {
                    at(where, step, x, y);
                    canvas.Dot(x, y, 1.6, sixel::LightRamp, 1.0);
                }
                at(where, 26, x, y);
                canvas.Ball(x, y, 3.5, ramp, 1.0);

                const std::string value = Format("%.4g", knob.value);
                const std::string name = knob.name.substr(0, Cell - 4 - std::min<size_t>(value.size(), 5));
                const int used = (int)(name.size() + value.size()) + 3;
                const int before = std::max((Cell - used) / 2, 0), after = std::max(Cell - used - before, 0);
                names += std::string(before, ' ') + (mine ? std::string(Amber) + "▸ " : std::string("  ")) + name + " " + value + Plain
                    + std::string(after, ' ');
            }
            const std::string gap = Place(lines.size(), 0, canvas);
            for (int r = 0; r < 3; r++)
                lines.push_back(gap);
            lines.push_back(names);
        }
    }

    // Oscilloscopio e curva ingresso -> uscita, in un'immagine sola: l'onda scorre, un pallino percorre la curva
    void Scope(std::vector<std::string>& lines, float level, int period)
    {
        constexpr int Columns = 74, Wide = 520, Side = 180;
        const int rows = std::max((int)(TopRows + Body()) - (int)lines.size() - 1, 6), total = (int)waveOut.size();
        sixel::Canvas canvas(Columns * CellWidth, rows * CellHeight);
        const int high = canvas.height, middle = high / 2, left = Columns * CellWidth - Side;
        const double reach = middle - 8;

        auto frame = [&](int x, int w)
        {
            canvas.Rect(x, 0, w, 1, sixel::Dim), canvas.Rect(x, high - 1, w, 1, sixel::Dim);
            canvas.Rect(x, 0, 1, high, sixel::Dim), canvas.Rect(x + w - 1, 0, 1, high, sixel::Dim);
        };
        frame(0, Wide), frame(left, Side);
        for (int x = 4; x < Wide - 4; x += 8)    // il reticolo
            canvas.Rect(x, middle, 2, 1, sixel::Dim);
        for (int i = 1; i < 8; i++)
            for (int y = 6; y < high - 6; y += 10)
                canvas.Rect(i * Wide / 8, y, 1, 2, sixel::Dim);

        // il campione che sta nella colonna x: si va avanti di 0,6 periodi al secondo (i periodi sono interi, gira tondo)
        const double start = std::fmod(std::chrono::duration<double>(painted.time_since_epoch()).count() * 0.6 * period, total);
        auto read = [&](const std::vector<float>& wave, double at)
        {
            const double t = std::fmod(at, total);
            const int i = (int)t;
            return (double)wave[i] + (t - i) * (wave[(i + 1) % total] - wave[i]);
        };
        auto sample = [&](int x) { return start + (double)(x - 2) / (Wide - 5) * total * 5 / 6; };    // due periodi e mezzo
        auto row = [&](double v) { return middle - v / waveScale * reach; };
        // l'onda pulita: media e fondamentale dell'uscita; lo scarto da lei è la distorsione
        auto clean = [&](double at)
        {
            const double angle = 6.283185307179586 * at / period;
            return waveMean + waveRe * std::cos(angle) + waveIm * std::sin(angle);
        };
        for (int x = 2; x < Wide - 2; x++)
        {
            const double at = sample(x);
            const int a = (int)std::lround(row(read(waveOut, at))), c = (int)std::lround(row(clean(at)));
            for (int y = std::min(a, c); y <= std::max(a, c); y++)
                canvas.Glow(x, y, sixel::AmberRamp, 0.45);
        }
        for (int x = 2; x < Wide - 2; x++)
            if ((x / 9) % 2 == 0)
                canvas.Dot(x, row(read(waveIn, sample(x))), 0.8, sixel::LightRamp, 0.45);
        double last = row(read(waveOut, sample(2)));
        for (int x = 2; x < Wide - 2; x++)
        {
            const double now = row(read(waveOut, sample(x)));
            const int steps = (int)std::fabs(now - last) + 1;
            for (int i = 1; i <= steps; i++)
            {
                const double y = last + (now - last) * i / steps, xx = x - 1 + (double)i / steps;
                canvas.Dot(xx, y, 3.6, sixel::BlueRamp, 0.22);    // l'alone
                canvas.Dot(xx, y, 1.3, sixel::BlueRamp, 1.0);
            }
            last = now;
        }
        canvas.Ball(Wide - 3, last, 4, sixel::BlueRamp, 1.0);

        // la curva: in orizzontale l'ingresso, in verticale l'uscita
        const double cx = left + Side / 2.0, half = Side / 2.0 - 12;
        auto point = [&](double at, double& x, double& y)
        {
            x = cx + read(waveIn, at) / level * half, y = row(read(waveOut, at));
        };
        for (int x = left + 6; x < left + Side - 6; x += 8)
            canvas.Rect(x, middle, 2, 1, sixel::Dim);
        for (int y = 6; y < high - 6; y += 8)
            canvas.Rect((int)cx, y, 1, 2, sixel::Dim);
        for (int i = 0; i <= 4 * period; i++)
        {
            double x, y;
            point(i / 4.0, x, y);
            canvas.Dot(x, y, 1.1, sixel::VioletRamp, 0.8);
        }
        const double head = sample(Wide - 3);
        for (int tail = 10; tail >= 0; tail--)
        {
            double x, y;
            point(head - tail * 3 + total, x, y);
            canvas.Ball(x, y, 5 - 0.35 * tail, sixel::AmberRamp, 1.0 - 0.07 * tail);
        }

        const std::string gap = Place(lines.size(), 0, canvas);
        for (int r = 0; r < rows; r++)
            lines.push_back(gap);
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
            waveMean = mean;
            for (int harmonic = 1; harmonic <= 30; harmonic++)
            {
                double re = 0, im = 0;
                for (int i = 0; i < Shown; i++)
                {
                    const double angle = Turn * harmonic * i / Period;
                    re += waveOut[i] * std::cos(angle), im += waveOut[i] * std::sin(angle);
                }
                (harmonic == 1 ? first : rest) += re * re + im * im;
                if (harmonic == 1)
                    waveRe = 2 * re / Shown, waveIm = 2 * im / Shown;
            }
            waveGain = 10 * std::log10(std::max(square, 1e-20) / (Level * Level / 2.0));
            waveDistortion = first > 0 ? 100 * std::sqrt(rest / first) : 0;
            for (float v : waveOut)    // girando le manopole la scala non torna indietro, così il volume si vede
                waveScale = std::max(waveScale, std::fabs(v));
        }

        const std::string numbers = Format("volume %+.1f dB   distorsione %.1f%%", waveGain, waveDistortion);
        const std::string legend = std::string(Grey) + "ingresso ┄┄" + Plain + "  " + Blue + "uscita ──" + Plain;
        if (graphics)
        {
            lines.push_back(legend + "  " + Amber + "scarto" + Plain + "   " + numbers);
            if (!waveOut.empty())
                Scope(lines, Level, Period);
            return;
        }
        lines.push_back("");
        lines.push_back(legend + Grey + "  sinusoide 220 Hz" + Plain);
        if (waveOut.empty())
            return;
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
        lines.push_back(numbers);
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

    static constexpr int Views = 5;
    State last;
    std::recursive_mutex mutex;
    std::thread painter;
    std::atomic<bool> running{ false };
    std::atomic<char> pending{ 0 };
    bool dirty = false, closing = false;
    std::chrono::steady_clock::time_point opened{};
    std::vector<std::string> frozen;
    size_t bestSeen[2] = {};
    std::chrono::steady_clock::time_point born[2]{};
    std::chrono::steady_clock::time_point synced{};
    size_t version = 0;
    std::vector<double> waveKey;
    std::vector<float> waveIn, waveOut;
    float waveScale = 0.25f;
    double waveGain = 0, waveDistortion = 0, waveMean = 0, waveRe = 0, waveIm = 0;
    bool graphics = false;
    sixel::Palette palette{};
    std::vector<Picture> pictures;
    std::vector<Picture> frozenPictures;
    std::vector<std::string> shown, shownPictures;
    std::string shownLayout;
    int view = 0;
    bool details = false;
    size_t selected = 0;
    std::vector<float> previous, older;
    float changeScale = 0, changedMost = 0;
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

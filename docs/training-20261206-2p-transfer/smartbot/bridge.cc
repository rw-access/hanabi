#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <vector>
#include "Hanabi.h"
#include "SmartBot.h"

using namespace Hanabi;
constexpr int PLAYER_COUNT = 2;
constexpr int HAND_SIZE = 5;
constexpr int ACTION_COUNT = 20;

// Reuse the instrumented Server event stream. Human-friendly debugging
// entries may contain unrevealed cards, so only numeric events leave it.
class NumericBuffer : public std::streambuf {
    std::string line_;
    int overflow(int ch) override {
        if (ch == traits_type::eof()) return traits_type::not_eof(ch);
        if (ch == '\n') {
            if (line_.compare(0, 6, "@move ") == 0)
                std::cout << line_ << std::endl;
            line_.clear();
        } else {
            line_.push_back(static_cast<char>(ch));
        }
        return ch;
    }
};

class PipePolicy : public Bot {
public:
    void pleaseObserveBeforeMove(const Server&) override {}
    void pleaseObserveBeforeDiscard(const Server&, int, int) override {}
    void pleaseObserveBeforePlay(const Server&, int, int) override {}
    void pleaseObserveColorHint(const Server&, int, int, Color, CardIndices) override {}
    void pleaseObserveValueHint(const Server&, int, int, Value, CardIndices) override {}
    void pleaseObserveAfterMove(const Server&) override {}

    void pleaseMakeMove(Server& server) override {
        const int seat = server.whoAmI();
        if (seat != server.activePlayer()) throw std::runtime_error("unexpected observer");
        std::uint64_t legal = 0;
        const auto allow = [&legal](int id) { legal |= std::uint64_t(1) << id; };
        for (int slot = 0; slot < server.sizeOfHandOfPlayer(seat); ++slot) {
            if (server.discardingIsAllowed()) allow(slot);
            allow(HAND_SIZE + slot);
        }
        if (server.hintStonesRemaining() > 0) {
            for (int r = 0; r < PLAYER_COUNT - 1; ++r) {
                const int recipient = (seat + 1 + r) % PLAYER_COUNT;
                for (const Card card : server.handOfPlayer(recipient)) {
                    allow(2 * HAND_SIZE + 5 * r + int(card.color));
                    allow(2 * HAND_SIZE + 5 * (PLAYER_COUNT - 1) + 5 * r + int(card.value) - 1);
                }
            }
        }
        std::cout << "@want " << seat << ' ' << legal << std::endl;
        int move;
        if (!(std::cin >> move) || move < 0 || move >= ACTION_COUNT || !(legal & (std::uint64_t(1) << move)))
            throw std::runtime_error("pipe supplied an illegal or missing move");
        if (move < HAND_SIZE) return server.pleaseDiscard(move);
        if (move < 2 * HAND_SIZE) return server.pleasePlay(move - HAND_SIZE);
        move -= 2 * HAND_SIZE;
        const bool rank = move >= 5 * (PLAYER_COUNT - 1);
        if (rank) move -= 5 * (PLAYER_COUNT - 1);
        const int recipient = (seat + 1 + move / 5) % PLAYER_COUNT;
        if (rank) return server.pleaseGiveValueHint(recipient, Value(move % 5 + 1));
        return server.pleaseGiveColorHint(recipient, Color(move % 5));
    }
};

class MixedFactory : public BotFactory {
    int pipe_;
public:
    explicit MixedFactory(int pipe) : pipe_(pipe) {}
    Bot* create(int index, int players, int hand) const override {
        if (index == pipe_) return new PipePolicy();
        return new SmartBot(index, players, hand);
    }
    void destroy(Bot* bot) const override { delete bot; }
};

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("expected pipe seat or -1 for stock table");
        const int seat = std::stoi(argv[1]);
        if (seat < -1 || seat >= PLAYER_COUNT) throw std::runtime_error("invalid pipe seat");
        std::array<std::array<int, 5>, 5> counts{};
        std::vector<Card> deck;
        for (int i = 0; i < 50; ++i) {
            int color, rank;
            if (!(std::cin >> color >> rank) || color < 0 || color >= 5 || rank < 0 || rank >= 5)
                throw std::runtime_error("invalid deck");
            const Card card(Color(color), rank + 1);
            if (++counts[color][rank] > card.count()) throw std::runtime_error("invalid deck multiplicity");
            deck.push_back(card);
        }
        NumericBuffer stream_buffer;
        std::ostream numeric(&stream_buffer);
        Server server;
        server.setLog(&numeric);
        const int score = server.runGame(MixedFactory(seat), PLAYER_COUNT, deck);
        std::cout << "@end " << score << ' ' << server.mulligansRemaining() << std::endl;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 2;
    }
}

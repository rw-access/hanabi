// Small C interface to the published Hanabi agent's own HLE encoder and game.
#include <algorithm>
#include <array>
#include <memory>
#include "canonical_encoders.h"

namespace hle = hanabi_learning_env;

struct Match {
  hle::HanabiGame game{{{"players", "2"}, {"random_start_player", "false"},
                         {"observation_type", "1"}, {"bomb", "0"}, {"seed", "0"}}};
  hle::HanabiState state{&game, 0};
  hle::CanonicalObservationEncoder encoder{&game};
  std::unique_ptr<hle::HanabiState> greedy_state;
  std::array<int, 50> deck{};
  int next = 0;

  bool draw() {
    while (!state.IsTerminal() && state.CurPlayer() == hle::kChancePlayerId) {
      if (next == 50) return false;
      int id = deck[next++];
      hle::HanabiMove m(hle::HanabiMove::kDeal, -1, -1, id / 5, id % 5);
      if (!state.MoveIsLegal(m)) return false;
      state.ApplyMove(m);
    }
    return true;
  }
};

extern "C" {
Match* open_match(const int* deck) {
  auto m = std::make_unique<Match>();
  std::copy_n(deck, 50, m->deck.begin());
  if (!m->draw()) return nullptr;
  m->greedy_state = std::make_unique<hle::HanabiState>(m->state);
  return m.release();
}
void close_match(Match* m) { delete m; }
int advance(Match* m, int uid) {
  if (uid < 0 || uid >= 20) return 0;
  auto action = m->game.GetMove(uid);
  if (!m->state.MoveIsLegal(action)) return 0;
  m->state.ApplyMove(action);
  // At zero exploration the greedy public action equals the executed action.
  // The upstream SAD actor records this transition before it deals the card.
  m->greedy_state = std::make_unique<hle::HanabiState>(m->state);
  return m->draw();
}
int encode(Match* m, int seat, float* out) {
  hle::HanabiObservation obs(m->state, seat, false);
  auto raw = m->encoder.Encode(obs, false, {}, false, {}, {}, false);
  hle::HanabiObservation greedy(*m->greedy_state, seat, false);
  auto extra = m->encoder.EncodeLastAction(greedy, {}, false, {});
  if (raw.size() != 783 || extra.size() != 55) return 0;
  std::copy(raw.begin(), raw.end(), out);
  std::copy(extra.begin(), extra.end(), out + raw.size());
  return 1;
}
unsigned mask(Match* m, int seat) {
  if (seat != m->state.CurPlayer()) return 1u << 20;
  unsigned bits = 0;
  for (auto a : m->state.LegalMoves(seat)) bits |= 1u << m->game.GetMoveUid(a);
  return bits;
}
void public_board(Match* m, int* out) {
  out[0] = m->state.CurPlayer(); out[1] = m->state.Score();
  out[2] = m->state.IsTerminal(); out[3] = m->state.LifeTokens();
  out[4] = m->state.InformationTokens(); out[5] = m->state.Deck().Size();
  std::copy(m->state.Fireworks().begin(), m->state.Fireworks().end(), out + 6);
}
}

// Bit-exact parity, adversarial edge-case, and ABBA perf test for lf::boltzAffinityCrop in featurise/boltz_affinity.h.
// Compile & run:
//   c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -ffp-contract=off -Ifeaturise \
//     featurise/boltz_affinity_perf_parity_test.cpp -o /tmp/boltz_aff_perf && /tmp/boltz_aff_perf
#include "boltz_affinity.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

// Verbatim independent reference matching pre-optimization boltzAffinityCrop.
std::vector<int> refBoltzAffinityCrop(const lf::Batch& b, const std::vector<float>& coords, int binderAsym) {
  const int T = b.tokens, D = b.dense;
  if (T < 0 || D < 0) throw std::runtime_error("boltzAffinityCrop: negative batch dimensions");
  if (coords.size() != (size_t)T * D * 3)
    throw std::runtime_error("--affinity-coords holds " + std::to_string(coords.size()) + " floats where " +
                             std::to_string(T) + " tokens x " + std::to_string(D) + " atoms x 3 want " + std::to_string((size_t)T * D * 3));
  const std::vector<int>& asym = b.outputAsymId.size() == (size_t)T ? b.outputAsymId : b.asymId;
  std::vector<char> binder(T, 0);
  bool anyBinder = false, anyReceptor = false;
  for (int t = 0; t < T; ++t) {
    if (asym[t] != binderAsym) continue;
    if (!b.isLigand[t]) throw std::runtime_error("Boltz-2 predicts the affinity of a ligand: the binder chain is a polymer");
    binder[t] = 1; anyBinder = true;
  }
  if (!anyBinder) throw std::runtime_error("--affinity-binder names no chain of this fold");
  for (int t = 0; t < T; ++t) if (!b.isLigand[t] && !b.isDna[t] && !b.isRna[t]) anyReceptor = true;
  if (!anyReceptor) throw std::runtime_error("Boltz-2's affinity head reads a protein receptor: this fold has none");
  std::vector<float> centre((size_t)T * 3);
  std::vector<int> atoms(T, 0);
  for (int t = 0; t < T; ++t) {
    int at = -1, live = 0;
    const bool firstAtom = b.isLigand[t] || (!b.isModified.empty() && b.isModified[t]);
    const std::string want = firstAtom ? "" : (b.isDna[t] || b.isRna[t]) ? "C1'" : "CA";
    for (int a = 0; a < D; ++a) {
      const size_t flat = (size_t)t * D + a;
      if (!(b.refMask[flat] > 0)) continue;
      ++live;
      if (at < 0 && (want.empty() || lf::atomNameAt(b, flat) == want)) at = a;
    }
    if (at < 0) throw std::runtime_error("token " + std::to_string(t) + " has no " + (want.empty() ? "atom" : want) + " to centre the affinity crop on");
    atoms[t] = live;
    for (int k = 0; k < 3; ++k) centre[(size_t)t * 3 + k] = coords[((size_t)t * D + at) * 3 + k];
  }
  std::vector<float> dist(T);
  for (int t = 0; t < T; ++t) {
    float best = INFINITY;
    for (int l = 0; l < T; ++l) {
      if (!binder[l]) continue;
      float s = 0;
      for (int k = 0; k < 3; ++k) { float d = centre[(size_t)t * 3 + k] - centre[(size_t)l * 3 + k]; s += d * d; }
      best = std::min(best, std::sqrt(s));
    }
    dist[t] = best;
  }
  std::vector<int> order(T);
  for (int t = 0; t < T; ++t) order[t] = t;
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return dist[x] < dist[y]; });
  const int NEIGHBOURHOOD = 10, MAX_TOKENS = 256, MAX_ATOMS = 2048, MAX_PROTEIN = 200;
  std::set<int> cropped, croppedProtein;
  int64_t totalAtoms = 0;
  for (int idx : order) {
    std::vector<int> chain;
    for (int t = 0; t < T; ++t) if (asym[t] == asym[idx]) chain.push_back(t);
    std::vector<int> take;
    if ((int)chain.size() <= NEIGHBOURHOOD) take = chain;
    else {
      const int64_t r = b.residueIndex[idx];
      auto window = [&](int64_t lo, int64_t hi) {
        std::vector<int> w;
        for (int t : chain) {
          const int64_t ri = b.residueIndex[t];
          if (ri >= lo && ri <= hi) w.push_back(t);
        }
        return w;
      };
      take = window(r, r);
      for (int64_t lo = r, hi = r; (int)take.size() < NEIGHBOURHOOD;) {
        if (r - lo >= NEIGHBOURHOOD)
          throw std::runtime_error("the affinity crop finds fewer than 10 tokens within 10 residues of token " + std::to_string(idx));
        --lo; ++hi;
        take = window(lo, hi);
      }
    }
    std::vector<int> fresh;
    int64_t freshAtoms = 0;
    for (int t : take) if (!cropped.count(t)) { fresh.push_back(t); freshAtoms += atoms[t]; }
    std::set<int> protein = croppedProtein;
    for (int t : fresh) if (!b.isLigand[t]) protein.insert(t);
    if ((int)fresh.size() > MAX_TOKENS - (int)cropped.size() || totalAtoms + freshAtoms > MAX_ATOMS || (int)protein.size() > MAX_PROTEIN) break;
    cropped.insert(fresh.begin(), fresh.end());
    totalAtoms += freshAtoms;
    croppedProtein = protein;
  }
  for (int t = 0; t < T; ++t)
    if (binder[t] && !cropped.count(t))
      throw std::runtime_error("the binder does not fit Boltz-2's affinity crop (256 tokens, 2,048 atoms)");
  return std::vector<int>(cropped.begin(), cropped.end());
}

void setName(lf::Batch& b, int tok, int slot, const char* nm) {
  const size_t flat = (size_t)tok * (size_t)b.dense + (size_t)slot;
  b.refMask[flat] = 1.f;
  for (int c = 0; c < 4 && nm[c]; ++c) b.refAtomNameChars[flat * 4u + (size_t)c] = (int)(unsigned char)nm[c] - 32;
}

struct Built { lf::Batch b; std::vector<float> coords; int binderAsym = 0; };

Built makeFixture(int nChains, int resPerChain, int nLig, uint64_t seed, bool unsortedRes = false, bool injectSpecial = false) {
  uint64_t rng = seed;
  auto nextU = [&]() { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return rng; };
  auto nextF = [&]() { return (float)((double)(nextU() & 0xffffu) / 65535.0 * 80.0 - 40.0); };

  Built out;
  lf::Batch& b = out.b;
  b.dense = 12;
  const int T = nChains * resPerChain + nLig;
  b.tokens = T;
  b.refMask.assign((size_t)T * (size_t)b.dense, 0.f);
  b.refAtomNameChars.assign((size_t)T * (size_t)b.dense * 4u, 0);
  b.asymId.assign((size_t)T, 0);
  b.residueIndex.assign((size_t)T, 0);
  b.isLigand.assign((size_t)T, 0);
  b.isDna.assign((size_t)T, 0);
  b.isRna.assign((size_t)T, 0);
  b.isModified.assign((size_t)T, 0);
  out.coords.assign((size_t)T * (size_t)b.dense * 3u, 0.f);

  int tok = 0;
  for (int c = 0; c < nChains; ++c) {
    const bool isRna = (c == nChains - 1 && nChains > 1 && (seed & 1u));
    for (int r = 0; r < resPerChain; ++r, ++tok) {
      b.asymId[tok] = c + 1;
      int ri = r + 1;
      if (unsortedRes) ri = resPerChain - r;
      if (injectSpecial && r == 3) ri = 2;  // duplicate residueIndex (atomized/modified multi-token)
      b.residueIndex[tok] = ri;
      if (isRna) {
        b.isRna[tok] = 1;
        setName(b, tok, 0, "P"); setName(b, tok, 1, "C4'"); setName(b, tok, 2, "C1'"); setName(b, tok, 3, "N9");
      } else {
        if (injectSpecial && r == 5) {
          b.isModified[tok] = 1;
          setName(b, tok, 0, "X1"); setName(b, tok, 1, "X2");
        } else {
          setName(b, tok, 0, "N"); setName(b, tok, 1, "CA"); setName(b, tok, 2, "C");
          setName(b, tok, 3, "O"); setName(b, tok, 4, "CB"); setName(b, tok, 5, "CG");
        }
      }
      const float x = nextF(), y = nextF(), z = nextF();
      for (int a = 0; a < 6; ++a) {
        const size_t off = ((size_t)tok * (size_t)b.dense + (size_t)a) * 3u;
        out.coords[off + 0] = x + a * 0.5f;
        out.coords[off + 1] = y;
        out.coords[off + 2] = z;
      }
    }
  }
  out.binderAsym = nChains + 1;
  for (int l = 0; l < nLig; ++l, ++tok) {
    b.asymId[tok] = out.binderAsym;
    b.residueIndex[tok] = 1;
    b.isLigand[tok] = 1;
    setName(b, tok, 0, "C1");
    const size_t off = ((size_t)tok * (size_t)b.dense) * 3u;
    out.coords[off + 0] = nextF() * 0.1f;
    out.coords[off + 1] = nextF() * 0.1f;
    out.coords[off + 2] = nextF() * 0.1f;
  }
  if (injectSpecial && T > 20) {
    // Inject NaN and huge 1e20f coordinates on non-binder tokens to test IEEE-754 min/sqrt parity.
    out.coords[((size_t)0 * (size_t)b.dense + 1) * 3u] = std::numeric_limits<float>::quiet_NaN();
    out.coords[((size_t)1 * (size_t)b.dense + 1) * 3u] = 1.0e20f;
    // Also test internal zero byte in refAtomNameChars ("C\0A" -> "CA")
    b.refAtomNameChars[((size_t)2 * (size_t)b.dense + 1) * 4u + 0] = 'C' - 32;
    b.refAtomNameChars[((size_t)2 * (size_t)b.dense + 1) * 4u + 1] = 0;
    b.refAtomNameChars[((size_t)2 * (size_t)b.dense + 1) * 4u + 2] = 'A' - 32;
    b.refAtomNameChars[((size_t)2 * (size_t)b.dense + 1) * 4u + 3] = 0;
  }
  return out;
}

void checkParity(const Built& fx, const char* label) {
  std::string errRef, errOpt;
  std::vector<int> ref, opt;
  try { ref = refBoltzAffinityCrop(fx.b, fx.coords, fx.binderAsym); } catch (const std::exception& e) { errRef = e.what(); }
  try { opt = lf::boltzAffinityCrop(fx.b, fx.coords, fx.binderAsym); } catch (const std::exception& e) { errOpt = e.what(); }
  require(errRef == errOpt, label);
  require(ref == opt, label);
}

}  // namespace

int main() {
  // 1. Fuzz & adversarial parity across 80 topologies (sorted, unsorted, negative/INT_MAX resIdx, NaN/1e20, errors).
  for (int i = 0; i < 80; ++i) {
    const int nCh = 1 + (i % 4);
    const int rPer = 8 + (i % 7) * 25;
    const int nLig = 1 + (i % 25);
    auto fx = makeFixture(nCh, rPer, nLig, 0x9e3779b97f4a7c15ULL + (uint64_t)i * 17ULL, (i % 3) == 1, (i % 2) == 0);
    if (i == 75) {
      // Extreme INT_MAX residue indices (no int overflow on lo/hi)
      for (int t = 0; t < rPer; ++t) fx.b.residueIndex[t] = INT_MAX - rPer + t;
    } else if (i == 76) {
      // Sparse gap -> triggers "< 10 tokens within 10 residues" refusal
      for (int t = 0; t < rPer; ++t) fx.b.residueIndex[t] = t * 50;
    } else if (i == 77) {
      // Unknown binder asym
      fx.binderAsym = 999;
    } else if (i == 78) {
      // Binder is polymer
      fx.binderAsym = 1;
    } else if (i == 79) {
      // Interleaved non-contiguous asymIds
      for (int t = 0; t < nCh * rPer; ++t) fx.b.asymId[t] = (t % nCh) + 1;
    }
    checkParity(fx, "fuzz_parity");
  }
  {
    // Edge cases: INT_MIN residueIndex, NaN/+Inf/-Inf on binder tokens, empty isModified, T==0, D==0.
    auto fxMin = makeFixture(2, 25, 4, 12345, false, false);
    for (int t = 0; t < 25; ++t) fxMin.b.residueIndex[t] = INT_MIN + t;
    fxMin.b.isModified.clear();
    checkParity(fxMin, "int_min_and_empty_isModified");

    auto fxInfBinder = makeFixture(2, 20, 4, 67890, false, false);
    const int bStart = 40;
    fxInfBinder.coords[((size_t)bStart * (size_t)fxInfBinder.b.dense) * 3u] = std::numeric_limits<float>::quiet_NaN();
    fxInfBinder.coords[((size_t)(bStart + 1) * (size_t)fxInfBinder.b.dense) * 3u] = std::numeric_limits<float>::infinity();
    fxInfBinder.coords[((size_t)(bStart + 2) * (size_t)fxInfBinder.b.dense) * 3u] = -std::numeric_limits<float>::infinity();
    checkParity(fxInfBinder, "nan_inf_binder_tokens");

    Built fxT0; fxT0.b.tokens = 0; fxT0.b.dense = 4; fxT0.binderAsym = 1;
    checkParity(fxT0, "T_zero");

    Built fxD0 = makeFixture(1, 5, 1, 999, false, false);
    fxD0.b.dense = 0; fxD0.b.refMask.clear(); fxD0.b.refAtomNameChars.clear(); fxD0.coords.clear();
    checkParity(fxD0, "D_zero");
  }
  std::printf("Fuzz parity (80 randomized + 4 extra edge topologies): 0 DIFFS\n");

  // 2. Paired ABBA benchmark across realistic Boltz-2 affinity workloads.
  struct Bench { const char* name; int ch, rPer, lig; };
  for (Bench bc : std::vector<Bench>{
      {"monomer_500_lig25",    1,  500, 25},
      {"dimer_1000_lig30",     2,  500, 30},
      {"complex_2000_lig30",   4,  500, 30},
      {"complex_4000_lig40",   4, 1000, 40}}) {
    auto fx = makeFixture(bc.ch, bc.rPer, bc.lig, 42);
    const auto ref = refBoltzAffinityCrop(fx.b, fx.coords, fx.binderAsym);
    const auto opt = lf::boltzAffinityCrop(fx.b, fx.coords, fx.binderAsym);
    require(ref == opt, bc.name);

    constexpr int REPS = 25;
    auto runRef = [&]() {
      size_t sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < REPS; ++i) sink += refBoltzAffinityCrop(fx.b, fx.coords, fx.binderAsym).size();
      auto t1 = std::chrono::steady_clock::now();
      if (sink == 999999999u) std::printf("never\n");
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / REPS;
    };
    auto runOpt = [&]() {
      size_t sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < REPS; ++i) sink += lf::boltzAffinityCrop(fx.b, fx.coords, fx.binderAsym).size();
      auto t1 = std::chrono::steady_clock::now();
      if (sink == 999999999u) std::printf("never\n");
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / REPS;
    };
    (void)runRef(); (void)runOpt();
    const double a1 = runRef(), b1 = runOpt(), b2 = runOpt(), a2 = runRef();
    const double refMs = 0.5 * (a1 + a2), optMs = 0.5 * (b1 + b2);
    std::printf("%-22s T=%4d kept=%3zu | orig=%.4f ms  opt=%.4f ms  speedup=%6.2fx  (DIFFS=0)\n",
                bc.name, fx.b.tokens, opt.size(), refMs, optMs, refMs / optMs);
  }

  std::printf("PASS boltz_affinity_perf_parity_test\n");
  return 0;
}

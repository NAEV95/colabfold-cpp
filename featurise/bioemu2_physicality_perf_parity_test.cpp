// Bit-exact parity, adversarial edge-case, and ABBA perf test for featurise/bioemu2_physicality.h.
// Compile & run:
//   c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -ffp-contract=off -Ifeaturise \
//     featurise/bioemu2_physicality_perf_parity_test.cpp -o /tmp/bioemu2_phys_perf && /tmp/bioemu2_phys_perf
#include "bioemu2_physicality.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace lf::bioemu2::physicality;
using lf::Json;
using lf::input::array;
using lf::input::dump;
using lf::input::field;
using lf::input::number;
using lf::input::object;
using lf::input::value;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

// Verbatim independent reference matching pre-optimization bioemu2_physicality.h.
namespace ref_phys {

struct RefProtein {
  std::vector<int> idx, res, chain, resOf, position;
  std::vector<std::string> names, labels, elements;
  std::vector<Pair> spans, bonds, declared;
  std::vector<uint8_t> isLigand, hasBackbone;
  std::vector<int8_t> stdIdx;

  explicit RefProtein(const Json& data) {
    auto requireArray = [&](const char* key) -> const std::vector<Json>& {
      const auto* node = data.get(key);
      if (!node || !node->isArray()) throw std::runtime_error(std::string("Missing physicality ") + key);
      return node->a;
    };
    const auto& all = requireArray("names");
    const size_t nAll = all.size();
    auto requireSameLength = [&](const char* key) -> const std::vector<Json>& {
      const auto& arr = requireArray(key);
      if (arr.size() != nAll) throw std::runtime_error(std::string("Invalid physicality ") + key + " length");
      return arr;
    };
    const auto& allAsym = requireSameLength("atomAsym");
    const auto& allRes = requireSameLength("residueIdx");
    const auto& allLabels = requireSameLength("labels");
    const auto& allElem = requireSameLength("element");
    const auto* model = data.get("modelResidueIdx");
    if (model && (!model->isArray() || model->a.size() != nAll))
      throw std::runtime_error("Invalid physicality model residue positions");
    std::map<int, std::set<int>> chains;
    std::set<int> hasStandard;
    for (size_t i = 0; i < nAll; ++i) {
      if (!all[i].isString()) throw std::runtime_error("physicality atom name must be a string");
      int c = integer(allAsym[i], "physicality chain");
      chains[c].insert(integer(allRes[i], "physicality residue", INT32_MIN));
      if (!allLabels[i].isString()) throw std::runtime_error("physicality residue label must be a string");
      if (standard(allLabels[i].s)) hasStandard.insert(c);
    }
    std::vector<int> where(nAll, -1);
    const auto& syms = lf::elementSymbols();
    for (size_t i = 0; i < nAll; ++i) {
      int c = (int)allAsym[i].n;
      if (chains[c].size() < 2 || !hasStandard.count(c)) continue;
      where[i] = (int)idx.size();
      idx.push_back((int)i);
      names.push_back(all[i].s);
      labels.push_back(allLabels[i].s);
      res.push_back((int)allRes[i].n);
      chain.push_back(c);
      position.push_back(model ? integer(model->a[i], "physicality model residue", INT32_MIN) : res.back());
      int z = integer(allElem[i], "physicality element");
      if (z < 0 || (size_t)z > syms.size()) throw std::runtime_error("Invalid physicality element");
      elements.push_back(z ? syms[z - 1] : "X");
    }
    auto readEdges = [&](const char* key) {
      const auto& rows = requireArray(key);
      std::vector<Pair> out;
      for (const auto& row : rows) {
        if (!row.isArray() || row.a.size() != 2) throw std::runtime_error("Invalid physicality edge");
        int a = integer(row.a[0], "physicality atom"), b = integer(row.a[1], "physicality atom");
        if ((size_t)a >= nAll || (size_t)b >= nAll) throw std::runtime_error("Physicality edge outside topology");
        if (where[a] >= 0 && where[b] >= 0) out.push_back(pair(where[a], where[b]));
      }
      std::sort(out.begin(), out.end());
      out.erase(std::unique(out.begin(), out.end()), out.end());
      return out;
    };
    bonds = readEdges("bonds");
    declared = readEdges("declared");
    const int n = (int)idx.size();
    for (int lo = 0, k = 1; k <= n; ++k)
      if (k == n || res[k] != res[lo] || chain[k] != chain[lo]) { spans.push_back({lo, k}); lo = k; }
    resOf.resize(n);
    for (size_t k = 0; k < spans.size(); ++k)
      for (int a = spans[k].first; a < spans[k].second; ++a) resOf[a] = (int)k;
    std::vector<uint8_t> bbMask(spans.size(), 0);
    auto isNamePair = [](std::string_view a, std::string_view b, std::string_view x, std::string_view y) {
      return (a == x && b == y) || (a == y && b == x);
    };
    for (auto [a, b] : bonds) {
      if (resOf[a] != resOf[b]) continue;
      uint8_t& m = bbMask[resOf[a]];
      if (isNamePair(names[a], names[b], "N", "CA")) m |= 1;
      else if (isNamePair(names[a], names[b], "CA", "C")) m |= 2;
      else if (isNamePair(names[a], names[b], "C", "O")) m |= 4;
    }
    isLigand.assign(spans.size(), 0);
    hasBackbone.assign(spans.size(), 0);
    stdIdx.assign(spans.size(), -1);
    for (size_t k = 0; k < spans.size(); ++k) {
      const std::string& lbl = labels[spans[k].first];
      stdIdx[k] = (int8_t)standardIndex(lbl);
      isLigand[k] = isLigandName(lbl) ? 1 : 0;
      hasBackbone[k] = (stdIdx[k] >= 0 || bbMask[k] == 7) ? 1 : 0;
    }
  }
};

Window refWindow(const RefProtein& p, int a, int b) {
  std::string_view ea = p.elements[a], eb = p.elements[b];
  if (ea > eb) std::swap(ea, eb);
  if (ea == "S" && eb == "S") return {1.8, 2.25};
  if (ea == "C") {
    if (eb == "C") return {1.1, 1.8};
    if (eb == "N") return {1.1, 1.7};
    if (eb == "O") return {1.0, 1.6};
    if (eb == "S") return {1.55, 2.1};
    if (eb == "SE") return {1.7, 2.25};
  }
  return {1.0, 1.9};
}

int refMaxValence(std::string_view el) {
  if (el.size() == 1) {
    if (el[0] == 'O') return 2;
    if (el[0] == 'S') return 6;
    if (el[0] == 'P') return 5;
  }
  return 4;
}

Stats refTopology(const RefProtein& p) {
  struct EdgeKey {
    int r1; std::string_view a1; int r2; std::string_view a2;
    bool operator<(const EdgeKey& o) const { return std::tie(r1, a1, r2, a2) < std::tie(o.r1, o.a1, o.r2, o.a2); }
    bool operator==(const EdgeKey& o) const { return r1 == o.r1 && a1 == o.a1 && r2 == o.r2 && a2 == o.a2; }
  };
  auto makeEdge = [](int r1, std::string_view a1, int r2, std::string_view a2) -> EdgeKey {
    return (r1 > r2 || (r1 == r2 && a1 > a2)) ? EdgeKey{r2, a2, r1, a1} : EdgeKey{r1, a1, r2, a2};
  };
  int duplicates = 0, mismatch = 0;
  std::vector<EdgeKey> expected, current;
  std::vector<std::string_view> have;
  std::map<int, int> previous;
  const auto& refs = references();
  for (size_t k = 0; k < p.spans.size(); ++k) {
    auto [lo, hi] = p.spans[k];
    int c = p.chain[lo];
    if (p.isLigand[k]) { previous.erase(c); continue; }
    have.clear();
    for (int a = lo; a < hi; ++a) have.push_back(p.names[a]);
    std::sort(have.begin(), have.end());
    have.erase(std::unique(have.begin(), have.end()), have.end());
    duplicates += (int)have.size() != hi - lo;
    const int si = p.stdIdx[k];
    if (si >= 0) {
      const auto& refAtoms = refs[si].atoms;
      bool eq = have.size() == refAtoms.size();
      for (size_t i = 0; eq && i < have.size(); ++i) eq = (have[i] == refAtoms[i]);
      mismatch += !eq;
    }
    if (p.hasBackbone[k]) {
      const int rk = (int)k;
      expected.push_back(makeEdge(rk, "N", rk, "CA"));
      expected.push_back(makeEdge(rk, "CA", rk, "C"));
      expected.push_back(makeEdge(rk, "C", rk, "O"));
      if (si >= 0) for (const auto& [a, b] : refs[si].side) expected.push_back(makeEdge(rk, a, rk, b));
      auto pit = previous.find(c);
      if (pit != previous.end() && p.position[lo] == p.position[p.spans[pit->second].first] + 1LL)
        expected.push_back(makeEdge(pit->second, "C", rk, "N"));
      previous[c] = rk;
    } else previous.erase(c);
  }
  for (auto [a, b] : p.declared)
    if (p.stdIdx[p.resOf[a]] >= 0 && p.stdIdx[p.resOf[b]] >= 0)
      expected.push_back(makeEdge(p.resOf[a], p.names[a], p.resOf[b], p.names[b]));
  std::sort(expected.begin(), expected.end());
  expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
  for (auto [a, b] : p.bonds) {
    const int ra = p.resOf[a], rb = p.resOf[b];
    EdgeKey edge = makeEdge(ra, p.names[a], rb, p.names[b]);
    if ((p.stdIdx[ra] >= 0 && p.stdIdx[rb] >= 0 && !p.isLigand[ra] && !p.isLigand[rb]) ||
        std::binary_search(expected.begin(), expected.end(), edge))
      current.push_back(edge);
  }
  std::sort(current.begin(), current.end());
  current.erase(std::unique(current.begin(), current.end()), current.end());
  int different = 0;
  size_t i = 0, j = 0;
  while (i < expected.size() && j < current.size()) {
    if (expected[i] == current[j]) { ++i; ++j; }
    else if (expected[i] < current[j]) { ++different; ++i; }
    else { ++different; ++j; }
  }
  different += (int)(expected.size() - i) + (int)(current.size() - j);
  return {{"duplicate_atoms", duplicates}, {"atoms_mismatch", mismatch}, {"bonds_mismatch", different}};
}

Stats refGeometry(const RefProtein& p, const std::vector<Point>& c) {
  int badBackbone = 0, badSidechain = 0, badSulfur = 0, withinClashes = 0, valenceExceeded = 0;
  int isolatedAtoms = 0, sameChainClashes = 0, crossChainClashes = 0, nonFinite = 0;
  auto makeStats = [&]() -> Stats {
    return {{"bad_bonds_backbone", badBackbone}, {"bad_bonds_sidechain", badSidechain},
            {"bad_bonds_sulfur", badSulfur}, {"within_residue_clashes", withinClashes},
            {"valence_exceeded", valenceExceeded}, {"isolated_atoms", isolatedAtoms},
            {"same_chain_residue_clashes", sameChainClashes},
            {"cross_chain_residue_clashes", crossChainClashes}, {"non_finite_atoms", nonFinite}};
  };
  for (const auto& xyz : c)
    if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2])) ++nonFinite;
  if (nonFinite) return makeStats();
  auto outside = [&](int a, int b, Window w) {
    double d = std::sqrt(distance2(c, a, b));
    return d < w.first || d > w.second;
  };
  const auto& refs = references();
  std::vector<uint8_t> bad(p.spans.size(), 0);
  std::vector<Pair> covered;
  std::map<int, int> previous;
  std::vector<std::pair<std::string_view, int>> by;
  auto findBy = [&](std::string_view name) -> int {
    for (const auto& kv : by) if (kv.first == name) return kv.second;
    return -1;
  };
  static constexpr std::array<std::tuple<std::string_view, std::string_view, Window>, 4> mainBonds = {{
      {"N", "CA", {1.25, 1.70}}, {"CA", "C", {1.35, 1.70}}, {"C", "O", {0.95, 1.5}}, {"C", "OXT", {0.95, 1.5}}}};
  for (size_t k = 0; k < p.spans.size(); ++k) {
    auto [lo, hi] = p.spans[k];
    int ch = p.chain[lo];
    if (p.isLigand[k]) { previous.erase(ch); continue; }
    by.clear();
    for (int a = lo; a < hi; ++a) {
      std::string_view nm = p.names[a];
      bool found = false;
      for (auto& kv : by) if (kv.first == nm) { kv.second = a; found = true; break; }
      if (!found) by.push_back({nm, a});
    }
    const int si = p.stdIdx[k];
    if (si >= 0) {
      bad[k] = ((int)by.size() != hi - lo) ? 1 : 0;
      for (const auto& name : refs[si].atoms)
        if (!isBackboneAtom(name) && findBy(name) < 0) bad[k] = 1;
    }
    if (p.hasBackbone[k]) {
      auto add = [&](int a, int b, Window w) { badBackbone += outside(a, b, w); covered.push_back(pair(a, b)); };
      for (const auto& [na, nb, w] : mainBonds) {
        int ia = findBy(na), ib = findBy(nb);
        if (ia >= 0 && ib >= 0) add(ia, ib, w);
      }
      int iN = findBy("N"), iC = findBy("C");
      auto pit = previous.find(ch);
      if (pit != previous.end() && iN >= 0 && p.position[lo] == p.position[pit->second] + 1LL)
        add(pit->second, iN, {1.05, 1.65});
      if (iC >= 0) previous[ch] = iC;
      else previous.erase(ch);
    } else previous.erase(ch);
    if (si < 0) continue;
    for (const auto& [na, nb] : refs[si].side) {
      int ia = findBy(na), ib = findBy(nb);
      if (ia >= 0 && ib >= 0) {
        if (!bad[k] && outside(ia, ib, refWindow(p, ia, ib))) bad[k] = 1;
        covered.push_back(pair(ia, ib));
      }
    }
    for (size_t i = 0; !bad[k] && i < by.size(); ++i)
      for (size_t j = i + 1; j < by.size(); ++j)
        if (distance2(c, by[i].second, by[j].second) < 0.25) { bad[k] = 1; break; }
  }
  std::sort(covered.begin(), covered.end());
  for (auto [a, b] : p.bonds) {
    if (p.elements[a] == "S" && p.elements[b] == "S") badSulfur += outside(a, b, {1.8, 2.25});
    if (p.isLigand[p.resOf[a]] || p.isLigand[p.resOf[b]] || std::binary_search(covered.begin(), covered.end(), Pair{a, b}))
      continue;
    if (outside(a, b, refWindow(p, a, b))) bad[p.resOf[a]] = bad[p.resOf[b]] = 1;
  }
  for (size_t k = 0; k < p.spans.size(); ++k) if (!p.isLigand[k]) badSidechain += bad[k];
  const int n = (int)c.size();
  std::vector<int> bondOff(n + 1, 0);
  for (auto [a, b] : p.bonds) ++bondOff[a + 1];
  for (int i = 0; i < n; ++i) bondOff[i + 1] += bondOff[i];
  std::vector<int> bondNbr(bondOff[n]);
  {
    std::vector<int> cur(bondOff.begin(), bondOff.begin() + n);
    for (auto [a, b] : p.bonds) bondNbr[cur[a]++] = b;
  }
  auto isBonded = [&](int a, int b) {
    for (int i = bondOff[a], e = bondOff[a + 1]; i < e; ++i) if (bondNbr[i] == b) return true;
    return false;
  };
  std::vector<uint8_t> protein(n), eligible(n), cys(n);
  std::vector<int> inferred(n, 0), neighbors(n, 0), partners(n, 0), cysAtoms;
  for (int a = 0; a < n; ++a) {
    const int r = p.resOf[a], si = p.stdIdx[r];
    protein[a] = !p.isLigand[r];
    eligible[a] = protein[a] && !isBackboneAtom(p.names[a]) && p.names[a] != "OXT" &&
                  (si < 0 || refs[si].hasAtom(p.names[a]));
    cys[a] = (p.labels[a] == "CYS" && p.names[a] == "SG" && p.elements[a] == "S") ? 1 : 0;
    if (cys[a]) cysAtoms.push_back(a);
  }
  struct Cell { double x, y, z; bool operator==(const Cell& o) const { return x == o.x && y == o.y && z == o.z; } };
  auto normZero = [](double v) { return v == 0.0 ? 0.0 : v; };
  auto hashCell = [](const Cell& k) -> size_t {
    uint64_t a, b, d;
    std::memcpy(&a, &k.x, 8); std::memcpy(&b, &k.y, 8); std::memcpy(&d, &k.z, 8);
    uint64_t h = a * 0x9e3779b97f4a7c15ULL ^ (b * 0xbf58476d1ce4e5b9ULL) ^ (d * 0x94d049bb133111ebULL);
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
    return (size_t)h;
  };
  size_t cap = 16;
  while (cap < (size_t)n * 4) cap <<= 1;
  const size_t mask = cap - 1;
  struct Slot { Cell key; int head = -1; uint8_t used = 0; };
  std::vector<Slot> table(cap);
  std::vector<Cell> atomCell(n);
  std::vector<int> nextAtom(n, -1);
  for (int a = 0; a < n; ++a) {
    Cell cell{normZero(std::floor(c[a][0] / 2.25)), normZero(std::floor(c[a][1] / 2.25)),
              normZero(std::floor(c[a][2] / 2.25))};
    atomCell[a] = cell;
    size_t s = hashCell(cell) & mask;
    while (table[s].used && !(table[s].key == cell)) s = (s + 1) & mask;
    if (!table[s].used) { table[s].key = cell; table[s].used = 1; }
    nextAtom[a] = table[s].head;
    table[s].head = a;
  }
  auto visitFrom = [&](int a, auto&& fn) {
    const Cell& at = atomCell[a];
    double xs[3], ys[3], zs[3];
    int nx = 0, ny = 0, nz = 0;
    for (int d = -1; d <= 1; ++d) {
      double vx = normZero(at.x + d), vy = normZero(at.y + d), vz = normZero(at.z + d);
      if (!nx || vx != xs[nx - 1]) xs[nx++] = vx;
      if (!ny || vy != ys[ny - 1]) ys[ny++] = vy;
      if (!nz || vz != zs[nz - 1]) zs[nz++] = vz;
    }
    for (int ix = 0; ix < nx; ++ix)
      for (int iy = 0; iy < ny; ++iy)
        for (int iz = 0; iz < nz; ++iz) {
          Cell near{xs[ix], ys[iy], zs[iz]};
          size_t s = hashCell(near) & mask;
          while (table[s].used && !(table[s].key == near)) s = (s + 1) & mask;
          if (!table[s].used) continue;
          for (int b = table[s].head; b != -1; b = nextAtom[b])
            if (b > a) { double d = distance2(c, a, b); if (d <= 2.25 * 2.25) fn(a, b, d); }
        }
  };
  for (int a : cysAtoms) {
    visitFrom(a, [&](int u, int v, double d) {
      if (cys[v] && p.resOf[u] != p.resOf[v] && d >= 1.8 * 1.8) { ++partners[u]; ++partners[v]; }
    });
  }
  for (int a = 0; a < n; ++a) {
    visitFrom(a, [&](int u, int v, double d) {
      const bool bond = isBonded(u, v), pp = protein[u] && protein[v];
      if (pp && d < 1.0) ++withinClashes;
      if (pp && d <= 1.9 * 1.9) { ++inferred[u]; ++inferred[v]; }
      if (pp) {
        const double maxNeighbor = bond ? std::max(2.0, refWindow(p, u, v).second) : 2.0;
        if (d <= maxNeighbor * maxNeighbor) { ++neighbors[u]; ++neighbors[v]; }
      }
      bool clash = d < 4.0;
      if (clash && cys[u] && cys[v] && p.resOf[u] != p.resOf[v] && d >= 1.8 * 1.8 && partners[u] == 1 && partners[v] == 1)
        clash = false;
      if (p.resOf[u] != p.resOf[v] && !bond && clash) {
        if (p.chain[u] == p.chain[v]) { if (eligible[u] && eligible[v]) ++sameChainClashes; }
        else ++crossChainClashes;
      }
    });
  }
  for (int a = 0; a < n; ++a) {
    valenceExceeded += inferred[a] > refMaxValence(p.elements[a]);
    isolatedAtoms += protein[a] && neighbors[a] == 0;
  }
  return makeStats();
}

Json refCheck(const Json& data, const std::vector<Point>& coordinates, const std::string& mode) {
  static constexpr std::array<const char*, 11> checks = {
      "bad_bonds_backbone", "bad_bonds_sidechain", "bad_bonds_sulfur", "within_residue_clashes",
      "valence_exceeded", "isolated_atoms", "same_chain_residue_clashes", "cross_chain_residue_clashes",
      "duplicate_atoms", "atoms_mismatch", "bonds_mismatch"};
  static const std::map<std::string, std::array<double, 11>> presets = {
      {"no_violations", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"high_quality", {5, 10, 0, 5, 10, 1, 10, 5, 0, 0, 0}},
      {"high_quality_per_residue", {.05, .1, 0, .05, .1, .01, .1, .05, 0, 0, 0}}};
  if (mode != "no_filter" && !presets.count(mode)) throw std::runtime_error("Invalid --physicality preset: " + mode);
  Json result = object();
  field(result, "status") = value("not_checked");
  field(result, "reason") = {};
  field(result, "mode") = value(mode);
  field(result, "stats") = object();
  if (mode == "no_filter") return result;
  RefProtein p(data);
  if (p.idx.empty()) return result;
  const auto* namesNode = data.get("names");
  if (!namesNode || !namesNode->isArray() || coordinates.size() != namesNode->a.size())
    throw std::runtime_error("Physicality coordinates do not match the expected topology");
  std::vector<Point> selected;
  for (int i : p.idx) selected.push_back(coordinates.at(i));
  auto stats = refGeometry(p, selected);
  const auto graph = refTopology(p);
  stats.insert(graph.begin(), graph.end());
  std::string reason = stats["non_finite_atoms"] ? "non_finite_atoms" : "";
  if (reason.empty()) {
    const auto& limits = presets.at(mode);
    for (size_t i = 0; i < checks.size(); ++i) {
      double v = stats.at(checks[i]);
      if (mode == "high_quality_per_residue") v /= p.spans.size();
      if (v > limits[i]) { reason = checks[i]; break; }
    }
  }
  field(result, "status") = value(reason.empty() ? "passed" : "rejected");
  if (!reason.empty()) field(result, "reason") = value(reason);
  for (const auto& [k, v] : stats) field(field(result, "stats"), k) = number(v);
  return result;
}

}  // namespace ref_phys

struct SynthCase { Json data; std::vector<Point> coords; };

int elemZOf(const std::string& nm) {
  if (nm.empty()) return 6;
  if (nm == "SE") return 34;
  if (nm[0] == 'N') return 7;
  if (nm[0] == 'O') return 8;
  if (nm[0] == 'S') return 16;
  if (nm[0] == 'P') return 15;
  return 6;
}

SynthCase buildSyntheticProtein(int nChains, int resPerChain, bool adversarial) {
  static const std::array<const char*, 8> AA = {"ALA", "CYS", "GLY", "LEU", "SER", "PHE", "ASP", "MET"};
  const auto& refs = references();
  std::vector<std::string> names, labels;
  std::vector<int> resIdx, asym, elem, modelPos;
  std::vector<Pair> bonds, declared;
  std::vector<Point> coords;

  for (int c = 0; c < nChains; ++c) {
    int prevC = -1;
    const double cz = c * 5.0;
    for (int r = 0; r < resPerChain; ++r) {
      const char* lbl = AA[(r + c) & 7];
      const int si = standardIndex(lbl);
      const double cx = (r % 25) * 3.8 + (c & 1) * 1.1;
      const double cy = (r / 25) * 4.5 + (c >> 1) * 3.2;
      std::map<std::string, int> atomOf;
      int k = 0;
      for (const std::string& an : refs[si].atoms) {
        const int id = (int)names.size();
        atomOf[an] = id;
        names.push_back(an);
        labels.push_back(lbl);
        resIdx.push_back(r);
        modelPos.push_back(adversarial && r > 5 ? r + 2 : r);
        asym.push_back(c);
        elem.push_back(elemZOf(an));
        // Compact helical/folded-ish local offsets around (cx, cy, cz)
        const double ang = k * 0.85;
        coords.push_back({cx + 1.45 * std::cos(ang), cy + 1.45 * std::sin(ang), cz + 0.65 * (k % 3)});
        ++k;
      }
      if (adversarial && c == 0 && r == 1) {
        // Duplicate CA atom + non-standard atom X1 + OXT
        for (const char* extra : {"CA", "X1", "OXT"}) {
          names.push_back(extra);
          labels.push_back(lbl);
          resIdx.push_back(r);
          modelPos.push_back(r);
          asym.push_back(c);
          elem.push_back(extra[0] == 'O' ? 8 : 6);
          coords.push_back({cx + 0.1, cy + 0.1, cz + 0.1});
        }
      }
      if (atomOf.count("N") && atomOf.count("CA")) bonds.push_back({atomOf["N"], atomOf["CA"]});
      if (atomOf.count("CA") && atomOf.count("C")) bonds.push_back({atomOf["CA"], atomOf["C"]});
      if (atomOf.count("C") && atomOf.count("O")) bonds.push_back({atomOf["C"], atomOf["O"]});
      if (prevC >= 0 && atomOf.count("N")) bonds.push_back({prevC, atomOf["N"]});
      for (const auto& [a, b] : refs[si].side)
        if (atomOf.count(a) && atomOf.count(b)) bonds.push_back({atomOf[a], atomOf[b]});
      prevC = atomOf.count("C") ? atomOf["C"] : -1;
    }
  }
  if (adversarial) {
    // 3-way CYS SG cluster (tests deferred partners==1 vs partners==2) + LIG residue + MSE with SE
    const int base = (int)names.size();
    for (int i = 0; i < 3; ++i) {
      names.push_back("SG"); labels.push_back("CYS"); resIdx.push_back(100 + i); modelPos.push_back(100 + i);
      asym.push_back(i < 2 ? 0 : 1); elem.push_back(16);
      coords.push_back({50.0 + i * 1.95, 50.0, 50.0});
    }
    // Single clean 2-way disulfide pair
    names.push_back("SG"); labels.push_back("CYS"); resIdx.push_back(200); modelPos.push_back(200); asym.push_back(0); elem.push_back(16);
    coords.push_back({70.0, 70.0, 70.0});
    names.push_back("SG"); labels.push_back("CYS"); resIdx.push_back(201); modelPos.push_back(201); asym.push_back(1); elem.push_back(16);
    coords.push_back({71.95, 70.0, 70.0});
    // CYS pair with < 2.0 pair plus a third partner in (2.0, 2.25] (exercises partner counting outside d < 4.0)
    names.push_back("SG"); labels.push_back("CYS"); resIdx.push_back(210); modelPos.push_back(210); asym.push_back(0); elem.push_back(16);
    coords.push_back({80.0, 80.0, 80.0});
    names.push_back("SG"); labels.push_back("CYS"); resIdx.push_back(211); modelPos.push_back(211); asym.push_back(1); elem.push_back(16);
    coords.push_back({81.90, 80.0, 80.0});
    names.push_back("SG"); labels.push_back("CYS"); resIdx.push_back(212); modelPos.push_back(212); asym.push_back(0); elem.push_back(16);
    coords.push_back({84.05, 80.0, 80.0});  // 2.15 A from res 211 (d^2 = 4.6225 in (4.0, 5.0625])
    // Ligand + MSE residue (C-SE bond at 2.1 A > 2.0 to exercise wHi > 2.0 branch)
    const int lig = (int)names.size();
    names.push_back("C1"); labels.push_back("LIG"); resIdx.push_back(300); modelPos.push_back(300); asym.push_back(0); elem.push_back(6);
    coords.push_back({50.2, 50.0, 50.0});
    const int mse = (int)names.size();
    names.push_back("CE"); labels.push_back("MSE"); resIdx.push_back(301); modelPos.push_back(301); asym.push_back(0); elem.push_back(6);
    coords.push_back({90.0, 90.0, 90.0});
    names.push_back("SE"); labels.push_back("MSE"); resIdx.push_back(301); modelPos.push_back(301); asym.push_back(0); elem.push_back(34);
    coords.push_back({92.1, 90.0, 90.0});
    bonds.push_back({mse, mse + 1});
    declared.push_back({base, base + 1});
    (void)lig;
  }

  Json data = object();
  field(data, "names") = list(names);
  field(data, "labels") = list(labels);
  field(data, "residueIdx") = list(resIdx);
  field(data, "atomAsym") = list(asym);
  field(data, "element") = list(elem);
  if (adversarial) field(data, "modelResidueIdx") = list(modelPos);
  field(data, "bonds") = pairs(bonds);
  field(data, "declared") = pairs(declared);
  return {std::move(data), std::move(coords)};
}

void verifyCase(const char* label, const SynthCase& sc) {
  for (const std::string& mode : {"no_filter", "no_violations", "high_quality", "high_quality_per_residue"}) {
    const Json r = ref_phys::refCheck(sc.data, sc.coords, mode);
    const Json o = check(sc.data, sc.coords, mode);
    if (dump(r) != dump(o)) {
      std::cerr << "FAIL parity on " << label << " (" << mode << "):\n  ref=" << dump(r) << "\n  opt=" << dump(o) << "\n";
      std::exit(1);
    }
  }
}

}  // namespace

int main() {
  // 1. Adversarial parity suite (dense grid, sparse/giant fallback, NaN, interleaved chains, 3-way CYS, MSE, LIG, OXT, dups).
  verifyCase("adversarial_dense", buildSyntheticProtein(2, 20, true));

  {
    // Interleaved chains (specifically tests ChainInfo hasTwo when chains interleave)
    auto sc = buildSyntheticProtein(2, 6, false);
    Json inter = object();
    const auto& nA = sc.data.get("names")->a;
    const auto& lA = sc.data.get("labels")->a;
    const auto& rA = sc.data.get("residueIdx")->a;
    const auto& cA = sc.data.get("atomAsym")->a;
    const auto& eA = sc.data.get("element")->a;
    // Build small interleaved 2-chain JSON: c=0 r=0, c=1 r=0, c=0 r=1, c=1 r=1
    Json nm = array(), lb = array(), ri = array(), ca = array(), el = array();
    std::vector<Point> pts;
    const size_t half = nA.size() / 2;
    for (size_t i = 0; i < half; ++i) {
      nm.a.push_back(nA[i]); lb.a.push_back(lA[i]); ri.a.push_back(rA[i]); ca.a.push_back(cA[i]); el.a.push_back(eA[i]);
      pts.push_back(sc.coords[i]);
      nm.a.push_back(nA[half + i]); lb.a.push_back(lA[half + i]); ri.a.push_back(rA[half + i]);
      ca.a.push_back(cA[half + i]); el.a.push_back(eA[half + i]);
      pts.push_back(sc.coords[half + i]);
    }
    field(inter, "names") = std::move(nm);
    field(inter, "labels") = std::move(lb);
    field(inter, "residueIdx") = std::move(ri);
    field(inter, "atomAsym") = std::move(ca);
    field(inter, "element") = std::move(el);
    field(inter, "bonds") = array();
    field(inter, "declared") = array();
    verifyCase("interleaved_chains", {std::move(inter), std::move(pts)});
  }

  {
    // Giant coordinate fallback (> 2M cells and > 1e12 double-cell hash)
    auto sc = buildSyntheticProtein(2, 12, true);
    sc.coords[0] = {1.0e14, -1.0e14, 1.0e14};
    sc.coords[1] = {1.0e14 + 1.45, -1.0e14, 1.0e14};
    verifyCase("giant_coords_1e14_fallback", sc);
  }

  {
    // Non-finite NaN coordinate
    auto sc = buildSyntheticProtein(1, 8, false);
    sc.coords[3][1] = std::numeric_limits<double>::quiet_NaN();
    verifyCase("non_finite_nan", sc);
  }

  std::printf("Adversarial parity (4 presets x 4 edge topologies): 0 DIFFS\n");

  // 2. Paired ABBA benchmark across realistic protein complex sizes (both check() and geometry()).
  struct Bench { const char* name; int ch, rPer, reps; };
  for (Bench bc : std::vector<Bench>{
      {"monomer_1.4k",  1, 180, 12},
      {"dimer_5.6k",    2, 360,  8},
      {"complex_22k",   4, 720,  4}}) {
    auto sc = buildSyntheticProtein(bc.ch, bc.rPer, false);
    verifyCase(bc.name, sc);

    const ref_phys::RefProtein refP(sc.data);
    const Protein optP(sc.data);
    std::vector<Point> sel;
    for (int i : optP.idx) sel.push_back(sc.coords[i]);
    require(ref_phys::refGeometry(refP, sel) == geometry(optP, sel), bc.name);

    auto timeFn = [&](auto&& fn) {
      size_t sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < bc.reps; ++i) sink += fn();
      auto t1 = std::chrono::steady_clock::now();
      if (sink == 999999999u) std::printf("never\n");
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / bc.reps;
    };

    auto runCheckRef = [&]() { return ref_phys::refCheck(sc.data, sc.coords, "high_quality").o.size(); };
    auto runCheckOpt = [&]() { return check(sc.data, sc.coords, "high_quality").o.size(); };
    auto runGeomRef = [&]() { return ref_phys::refGeometry(refP, sel).size(); };
    auto runGeomOpt = [&]() { return geometry(optP, sel).size(); };

    (void)timeFn(runCheckRef); (void)timeFn(runCheckOpt);
    const double ca1 = timeFn(runCheckRef), cb1 = timeFn(runCheckOpt), cb2 = timeFn(runCheckOpt), ca2 = timeFn(runCheckRef);
    const double cRef = 0.5 * (ca1 + ca2), cOpt = 0.5 * (cb1 + cb2);

    (void)timeFn(runGeomRef); (void)timeFn(runGeomOpt);
    const double ga1 = timeFn(runGeomRef), gb1 = timeFn(runGeomOpt), gb2 = timeFn(runGeomOpt), ga2 = timeFn(runGeomRef);
    const double gRef = 0.5 * (ga1 + ga2), gOpt = 0.5 * (gb1 + gb2);

    std::printf("%-14s atoms=%5zu | check: %6.3f -> %6.3f ms (%5.2fx) | geom: %6.3f -> %6.3f ms (%5.2fx)  (DIFFS=0)\n",
                bc.name, sc.coords.size(), cRef, cOpt, cRef / cOpt, gRef, gOpt, gRef / gOpt);
  }

  std::printf("PASS bioemu2_physicality_perf_parity_test\n");
  return 0;
}

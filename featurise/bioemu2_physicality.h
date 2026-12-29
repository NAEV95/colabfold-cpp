// BioEmu2 @7846769's physicality report, matching LocalFold's
// shared/bioemu2/physicality.js. No coordinates are changed or samples removed.
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include "bioemu2_steering.h"
#include "input_files.h"

namespace lf::bioemu2::physicality {
using namespace lf::input;
using Pair = std::pair<int, int>;
using Window = std::pair<double, double>;
using Point = std::array<double, 3>;

inline Pair pair(int a, int b) { return std::minmax(a, b); }
inline std::pair<std::string, std::string> pair(std::string a, std::string b) { return std::minmax(a, b); }

inline const std::array<std::string_view, 20>& standards() {
  static constexpr std::array<std::string_view, 20> names = {
      "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
      "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  return names;
}
inline int standardIndex(std::string_view name) {
  const auto& s = standards();
  auto it = std::lower_bound(s.begin(), s.end(), name);
  return (it != s.end() && *it == name) ? (int)(it - s.begin()) : -1;
}
inline bool standard(std::string_view name) { return standardIndex(name) >= 0; }
inline bool isBackboneAtom(std::string_view s) { return s == "N" || s == "CA" || s == "C" || s == "O"; }
inline bool isLigandName(std::string_view s) {
  return s == "LIG" || (s.size() == 3 && s[0] == 'L' && s[1] == '0' && s[2] >= '1' && s[2] <= '9');
}

struct Reference {
  std::vector<std::string> atoms;
  std::vector<std::pair<std::string, std::string>> side;
  bool hasAtom(std::string_view name) const {
    auto it = std::lower_bound(atoms.begin(), atoms.end(), name);
    return it != atoms.end() && *it == name;
  }
};
inline const std::array<Reference, 20>& references() {
  static const auto refs = [] {
    std::array<Reference, 20> out;
    const auto& names = standards();
    for (size_t i = 0; i < names.size(); ++i) {
      const auto c = parseCcdComponent(standardComponentTexts().at(std::string(names[i])));
      auto& r = out[i];
      for (const auto& a : c.atoms) if (a.element != 1 && a.name != "OXT") r.atoms.push_back(a.name);
      std::sort(r.atoms.begin(), r.atoms.end());
      r.atoms.erase(std::unique(r.atoms.begin(), r.atoms.end()), r.atoms.end());
      for (const auto& b : c.bonds) {
        const auto& a = c.atoms.at(b.from).name;
        const auto& d = c.atoms.at(b.to).name;
        auto key = pair(a, d);
        if (r.hasAtom(a) && r.hasAtom(d) && key != pair("N", "CA") && key != pair("CA", "C") && key != pair("C", "O"))
          r.side.push_back(std::move(key));
      }
      std::sort(r.side.begin(), r.side.end());
      r.side.erase(std::unique(r.side.begin(), r.side.end()), r.side.end());
    }
    return out;
  }();
  return refs;
}

template <class T> inline Json list(const std::vector<T>& values) {
  Json out = array();
  out.a.reserve(values.size());
  for (const auto& v : values) {
    if constexpr (std::is_same_v<T, std::string>) out.a.push_back(value(v));
    else out.a.push_back(number(v));
  }
  return out;
}
inline Json pairs(const std::vector<Pair>& values) {
  Json out = array();
  out.a.reserve(values.size());
  for (auto [a, b] : values) { Json row = array(); row.a = {number(a), number(b)}; out.a.push_back(std::move(row)); }
  return out;
}

// Save the exact consumed topology before GPU execution, including atoms a
// predictor might omit. Coordinates are joined to these identities afterward.
template <class Numbering> inline Json metadata(const Features& f, const Job& job, Numbering numbering) {
  Json out = object();
  field(out, "names") = list(f.names);
  field(out, "labels") = list(f.labels);
  field(out, "residueIdx") = list(f.residueIdx);
  field(out, "atomAsym") = list(f.atomAsym);
  field(out, "element") = list(f.element);
  std::vector<int> positions;
  positions.reserve(f.atomKeys.size());
  for (size_t i = 0; i < f.atomKeys.size(); ++i) positions.push_back(modelPosition(f, i));
  if (positions != f.residueIdx) field(out, "modelResidueIdx") = list(positions);
  field(out, "bonds") = pairs(Graph::bondsOnly(f));
  Json keys = array();
  keys.a.reserve(f.atomKeys.size());
  std::map<std::tuple<std::string, int, std::string>, int> index;
  for (size_t i = 0; i < f.atomKeys.size(); ++i) {
    const auto& [chain, residue, atom] = f.atomKeys[i];
    index[f.atomKeys[i]] = (int)i;
    Json row = array();
    row.a = {value(chain), number(numbering(chain, residue)), value(atom)};
    keys.a.push_back(std::move(row));
  }
  field(out, "atomKeys") = std::move(keys);
  std::vector<Pair> declared;
  for (const auto* edges : {&job.bonds, &job.coordination})  // (every declared bond, as colabfold-jax reads bonded_atom_pairs)
    for (const auto& [a, b] : *edges) declared.push_back({index.at({a.chain, a.residue, a.atom}), index.at({b.chain, b.residue, b.atom})});
  field(out, "declared") = pairs(declared);
  return out;
}

enum ElemCode : uint8_t { EL_OTHER = 0, EL_C = 1, EL_N = 2, EL_O = 3, EL_S = 4, EL_SE = 5, EL_P = 6 };

inline ElemCode elemCodeOf(std::string_view el) {
  if (el.size() == 1) {
    switch (el[0]) {
      case 'C': return EL_C;
      case 'N': return EL_N;
      case 'O': return EL_O;
      case 'S': return EL_S;
      case 'P': return EL_P;
      default: return EL_OTHER;
    }
  }
  return el == "SE" ? EL_SE : EL_OTHER;
}

inline Window windowCode(ElemCode ea, ElemCode eb) {
  if (ea > eb) std::swap(ea, eb);
  if (ea == EL_S && eb == EL_S) return {1.8, 2.25};
  if (ea == EL_C) {
    if (eb == EL_C) return {1.1, 1.8};
    if (eb == EL_N) return {1.1, 1.7};
    if (eb == EL_O) return {1.0, 1.6};
    if (eb == EL_S) return {1.55, 2.1};
    if (eb == EL_SE) return {1.7, 2.25};
  }
  return {1.0, 1.9};
}

inline int maxValenceCode(ElemCode el) {
  if (el == EL_O) return 2;
  if (el == EL_S) return 6;
  if (el == EL_P) return 5;
  return 4;
}

struct StdTables {
  static constexpr uint16_t NONE = 0xFFFFu;
  std::vector<std::string> names;
  std::unordered_map<std::string_view, uint16_t> byName;
  uint16_t idN = NONE, idCA = NONE, idC = NONE, idO = NONE, idOXT = NONE, idSG = NONE;
  std::array<uint64_t, 20> refAtomMask{};
  std::array<uint64_t, 20> refNonBbMask{};
  std::array<std::vector<std::pair<uint16_t, uint16_t>>, 20> refSideIds;

  StdTables() {
    const auto& refs = references();
    names = {"N", "CA", "C", "O", "OXT", "SG"};
    for (const auto& r : refs)
      for (const auto& nm : r.atoms) names.push_back(nm);
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    // Standard 20 AA heavy atom names + OXT are ~37 distinct strings (< 64 for uint64_t bitmask).
    if (names.size() > 64) throw std::runtime_error("bioemu2 physicality: too many standard atom names");
    byName.reserve(names.size() * 2);
    for (size_t i = 0; i < names.size(); ++i) byName.emplace(names[i], (uint16_t)i);
    idN = byName.at("N");
    idCA = byName.at("CA");
    idC = byName.at("C");
    idO = byName.at("O");
    idOXT = byName.at("OXT");
    idSG = byName.at("SG");
    for (size_t i = 0; i < 20; ++i) {
      uint64_t m = 0, nb = 0;
      for (const auto& nm : refs[i].atoms) {
        const uint16_t id = byName.at(nm);
        m |= (1ULL << id);
        if (!isBackboneAtom(nm)) nb |= (1ULL << id);
      }
      refAtomMask[i] = m;
      refNonBbMask[i] = nb;
      refSideIds[i].reserve(refs[i].side.size());
      for (const auto& [a, b] : refs[i].side) refSideIds[i].push_back({byName.at(a), byName.at(b)});
    }
  }
  StdTables(const StdTables&) = delete;
  StdTables& operator=(const StdTables&) = delete;
  StdTables(StdTables&&) = delete;
  StdTables& operator=(StdTables&&) = delete;

  uint16_t lookup(std::string_view nm) const {
    auto it = byName.find(nm);
    return it == byName.end() ? NONE : it->second;
  }
};

inline const StdTables& stdTables() {
  static const StdTables tbl;
  return tbl;
}

struct Protein {
  std::vector<int> idx, res, chain, resOf, position;
  std::vector<std::string> names, labels, elements;
  std::vector<Pair> spans, bonds, declared;
  std::vector<uint8_t> isLigand, hasBackbone;
  std::vector<int8_t> stdIdx;
  // Compact pre-decoded fields built once on Protein construction.
  std::vector<ElemCode> elemCode;
  std::vector<uint16_t> nameId;
  std::vector<uint8_t> isCysSg;
  std::vector<int> bondOff, bondNbr, bondEdgeId;

  explicit Protein(const Json& data) {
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

    struct ChainInfo { int firstRes = 0; bool hasTwo = false, hasStd = false; };
    std::unordered_map<int, ChainInfo> chains;
    chains.reserve(32);
    int lastChain = 0;
    ChainInfo* lastInfo = nullptr;
    for (size_t i = 0; i < nAll; ++i) {
      if (!all[i].isString()) throw std::runtime_error("physicality atom name must be a string");
      const int c = integer(allAsym[i], "physicality chain");
      const int r = integer(allRes[i], "physicality residue", INT32_MIN);
      if (!allLabels[i].isString()) throw std::runtime_error("physicality residue label must be a string");
      ChainInfo* ci = (lastInfo && c == lastChain) ? lastInfo : nullptr;
      if (!ci) {
        auto [it, ins] = chains.emplace(c, ChainInfo{r, false, false});
        ci = &it->second;
        lastChain = c;
        lastInfo = ci;
      }
      if (!ci->hasTwo && r != ci->firstRes) ci->hasTwo = true;
      if (!ci->hasStd && standard(allLabels[i].s)) ci->hasStd = true;
    }

    const auto& tbl = stdTables();
    std::vector<int> where(nAll, -1);
    const auto& syms = elementSymbols();
    idx.reserve(nAll); names.reserve(nAll); labels.reserve(nAll);
    res.reserve(nAll); chain.reserve(nAll); position.reserve(nAll); elements.reserve(nAll);
    elemCode.reserve(nAll); nameId.reserve(nAll); isCysSg.reserve(nAll);
    lastInfo = nullptr;
    for (size_t i = 0; i < nAll; ++i) {
      const int c = (int)allAsym[i].n;
      ChainInfo* ci = (lastInfo && c == lastChain) ? lastInfo : &chains.at(c);
      lastChain = c; lastInfo = ci;
      if (!ci->hasTwo || !ci->hasStd) continue;
      where[i] = (int)idx.size();
      idx.push_back((int)i);
      names.push_back(all[i].s);
      labels.push_back(allLabels[i].s);
      res.push_back((int)allRes[i].n);
      chain.push_back(c);
      position.push_back(model ? integer(model->a[i], "physicality model residue", INT32_MIN) : res.back());
      const int z = integer(allElem[i], "physicality element");
      if (z < 0 || (size_t)z > syms.size()) throw std::runtime_error("Invalid physicality element");
      const std::string_view sym = z ? std::string_view(syms[z - 1]) : std::string_view("X");
      elements.emplace_back(sym);
      const ElemCode ec = elemCodeOf(sym);
      elemCode.push_back(ec);
      const uint16_t nid = tbl.lookup(all[i].s);
      nameId.push_back(nid);
      isCysSg.push_back((nid == tbl.idSG && ec == EL_S && allLabels[i].s == "CYS") ? 1 : 0);
    }
    auto readEdges = [&](const char* key) {
      const auto& rows = requireArray(key);
      std::vector<Pair> out;
      out.reserve(rows.size());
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

    bondOff.assign((size_t)n + 1, 0);
    for (auto [a, b] : bonds) ++bondOff[(size_t)a + 1];
    for (int i = 0; i < n; ++i) bondOff[(size_t)i + 1] += bondOff[(size_t)i];
    bondNbr.resize(bonds.size());
    bondEdgeId.resize(bonds.size());
    {
      std::vector<int> cur(bondOff.begin(), bondOff.begin() + n);
      for (size_t ei = 0; ei < bonds.size(); ++ei) {
        const int a = bonds[ei].first, b = bonds[ei].second;
        const int dst = cur[(size_t)a]++;
        bondNbr[(size_t)dst] = b;
        bondEdgeId[(size_t)dst] = (int)ei;
      }
    }

    std::vector<uint8_t> bbMask(spans.size(), 0);
    const uint16_t idN = tbl.idN, idCA = tbl.idCA, idC = tbl.idC, idO = tbl.idO;
    for (auto [a, b] : bonds) {
      if (resOf[a] != resOf[b]) continue;
      const uint16_t na = nameId[a], nb = nameId[b];
      uint8_t& m = bbMask[resOf[a]];
      if ((na == idN && nb == idCA) || (na == idCA && nb == idN)) m |= 1;
      else if ((na == idCA && nb == idC) || (na == idC && nb == idCA)) m |= 2;
      else if ((na == idC && nb == idO) || (na == idO && nb == idC)) m |= 4;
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

inline Window window(const Protein& p, int a, int b) {
  return windowCode(p.elemCode[a], p.elemCode[b]);
}
inline int maxValence(std::string_view el) {
  return maxValenceCode(elemCodeOf(el));
}

using Stats = std::map<std::string, int>;

inline Stats topology(const Protein& p) {
  const auto& tbl = stdTables();
  const auto& refs = references();
  std::unordered_map<std::string_view, uint32_t> extraIds;
  uint32_t nextExtra = (uint32_t)tbl.names.size();
  auto atomIdOf = [&](int a) -> uint32_t {
    const uint16_t id = p.nameId[a];
    if (id != StdTables::NONE) return id;
    auto [it, ins] = extraIds.emplace(p.names[a], nextExtra);
    if (ins) ++nextExtra;
    return it->second;
  };
  auto packEdge = [](int r1, uint32_t a1, int r2, uint32_t a2) -> std::pair<uint64_t, uint64_t> {
    const uint64_t k1 = ((uint64_t)(uint32_t)r1 << 32) | (uint64_t)a1;
    const uint64_t k2 = ((uint64_t)(uint32_t)r2 << 32) | (uint64_t)a2;
    return k1 <= k2 ? std::pair<uint64_t, uint64_t>{k1, k2} : std::pair<uint64_t, uint64_t>{k2, k1};
  };

  int duplicates = 0, mismatch = 0;
  std::vector<std::pair<uint64_t, uint64_t>> expected, current;
  expected.reserve(p.bonds.size() + p.declared.size() + 32);
  current.reserve(p.bonds.size());
  std::vector<std::string_view> have;
  have.reserve(24);
  std::unordered_map<int, int> previous;
  previous.reserve(32);
  const uint32_t idN = tbl.idN, idCA = tbl.idCA, idC = tbl.idC, idO = tbl.idO;

  for (size_t k = 0; k < p.spans.size(); ++k) {
    auto [lo, hi] = p.spans[k];
    const int c = p.chain[lo];
    if (p.isLigand[k]) { previous.erase(c); continue; }
    const int si = p.stdIdx[k];
    uint64_t seenMask = 0;
    bool anyNonStd = false, dup = false;
    for (int a = lo; a < hi; ++a) {
      const uint16_t nid = p.nameId[a];
      if (nid == StdTables::NONE) { anyNonStd = true; break; }
      const uint64_t bit = 1ULL << nid;
      if (seenMask & bit) dup = true;
      seenMask |= bit;
    }
    if (!anyNonStd) {
      duplicates += dup ? 1 : 0;
      if (si >= 0) mismatch += (seenMask != tbl.refAtomMask[si]) ? 1 : 0;
    } else {
      have.clear();
      for (int a = lo; a < hi; ++a) have.push_back(p.names[a]);
      std::sort(have.begin(), have.end());
      have.erase(std::unique(have.begin(), have.end()), have.end());
      duplicates += (int)have.size() != hi - lo;
      if (si >= 0) {
        const auto& refAtoms = refs[si].atoms;
        bool eq = have.size() == refAtoms.size();
        for (size_t i = 0; eq && i < have.size(); ++i) eq = (have[i] == refAtoms[i]);
        mismatch += !eq;
      }
    }
    if (p.hasBackbone[k]) {
      const int rk = (int)k;
      expected.push_back(packEdge(rk, idN, rk, idCA));
      expected.push_back(packEdge(rk, idCA, rk, idC));
      expected.push_back(packEdge(rk, idC, rk, idO));
      if (si >= 0)
        for (const auto& [a, b] : tbl.refSideIds[si]) expected.push_back(packEdge(rk, a, rk, b));
      auto pit = previous.find(c);
      if (pit != previous.end() && p.position[lo] == p.position[p.spans[pit->second].first] + 1LL)
        expected.push_back(packEdge(pit->second, idC, rk, idN));
      previous[c] = rk;
    } else previous.erase(c);
  }
  for (auto [a, b] : p.declared)
    if (p.stdIdx[p.resOf[a]] >= 0 && p.stdIdx[p.resOf[b]] >= 0)
      expected.push_back(packEdge(p.resOf[a], atomIdOf(a), p.resOf[b], atomIdOf(b)));
  std::sort(expected.begin(), expected.end());
  expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
  for (auto [a, b] : p.bonds) {
    const int ra = p.resOf[a], rb = p.resOf[b];
    const auto edge = packEdge(ra, atomIdOf(a), rb, atomIdOf(b));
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

inline double distance2(const std::vector<Point>& c, int a, int b) {
  const double dx = c[a][0] - c[b][0], dy = c[a][1] - c[b][1], dz = c[a][2] - c[b][2];
  return dx * dx + dy * dy + dz * dz;
}

inline Stats geometry(const Protein& p, const std::vector<Point>& c) {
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
    const double d = std::sqrt(distance2(c, a, b));
    return d < w.first || d > w.second;
  };
  const auto& tbl = stdTables();
  std::vector<uint8_t> bad(p.spans.size(), 0);
  std::vector<uint8_t> bondCovered(p.bonds.size(), 0);
  auto markCovered = [&](int a, int b) {
    if (a > b) std::swap(a, b);
    for (int e = p.bondOff[a], end = p.bondOff[a + 1]; e < end; ++e) {
      if (p.bondNbr[e] == b) { bondCovered[(size_t)p.bondEdgeId[e]] = 1; break; }
    }
  };

  std::unordered_map<int, int> previous;
  previous.reserve(32);
  std::array<int, 64> stdPos;
  stdPos.fill(-1);
  uint16_t touched[64];
  std::vector<int> byAtoms;
  byAtoms.reserve(24);
  std::vector<std::pair<std::string_view, int>> nonStdBy;
  nonStdBy.reserve(8);
  const std::array<std::tuple<uint16_t, uint16_t, Window>, 4> mainBonds = {{
      {tbl.idN, tbl.idCA, {1.25, 1.70}}, {tbl.idCA, tbl.idC, {1.35, 1.70}},
      {tbl.idC, tbl.idO, {0.95, 1.5}}, {tbl.idC, tbl.idOXT, {0.95, 1.5}}}};

  for (size_t k = 0; k < p.spans.size(); ++k) {
    auto [lo, hi] = p.spans[k];
    const int ch = p.chain[lo];
    if (p.isLigand[k]) { previous.erase(ch); continue; }
    int nTouched = 0;
    uint64_t seenMask = 0;
    nonStdBy.clear();
    for (int a = lo; a < hi; ++a) {
      const uint16_t nid = p.nameId[a];
      if (nid != StdTables::NONE) {
        if (stdPos[nid] < 0) { touched[nTouched++] = nid; seenMask |= (1ULL << nid); }
        stdPos[nid] = a;  // last atom wins on duplicate names, matching original
      } else {
        std::string_view nm = p.names[a];
        bool found = false;
        for (auto& kv : nonStdBy) if (kv.first == nm) { kv.second = a; found = true; break; }
        if (!found) nonStdBy.push_back({nm, a});
      }
    }
    const int distinctCount = nTouched + (int)nonStdBy.size();
    const int si = p.stdIdx[k];
    if (si >= 0) {
      bad[k] = (distinctCount != hi - lo || (seenMask & tbl.refNonBbMask[si]) != tbl.refNonBbMask[si]) ? 1 : 0;
    }
    if (p.hasBackbone[k]) {
      auto add = [&](int a, int b, Window w) { badBackbone += outside(a, b, w); markCovered(a, b); };
      for (const auto& [na, nb, w] : mainBonds) {
        const int ia = stdPos[na], ib = stdPos[nb];
        if (ia >= 0 && ib >= 0) add(ia, ib, w);
      }
      const int iN = stdPos[tbl.idN], iC = stdPos[tbl.idC];
      auto pit = previous.find(ch);
      if (pit != previous.end() && iN >= 0 && p.position[lo] == p.position[pit->second] + 1LL)
        add(pit->second, iN, {1.05, 1.65});
      if (iC >= 0) previous[ch] = iC;
      else previous.erase(ch);
    } else previous.erase(ch);
    if (si >= 0) {
      for (const auto& [na, nb] : tbl.refSideIds[si]) {
        const int ia = stdPos[na], ib = stdPos[nb];
        if (ia >= 0 && ib >= 0) {
          if (!bad[k] && outside(ia, ib, windowCode(p.elemCode[ia], p.elemCode[ib]))) bad[k] = 1;
          markCovered(ia, ib);
        }
      }
      if (!bad[k]) {
        byAtoms.clear();
        for (int t = 0; t < nTouched; ++t) byAtoms.push_back(stdPos[touched[t]]);
        for (const auto& kv : nonStdBy) byAtoms.push_back(kv.second);
        for (size_t i = 0; !bad[k] && i < byAtoms.size(); ++i) {
          const int ai = byAtoms[i];
          const double xi = c[ai][0], yi = c[ai][1], zi = c[ai][2];
          for (size_t j = i + 1; j < byAtoms.size(); ++j) {
            const int aj = byAtoms[j];
            const double dx = xi - c[aj][0], dy = yi - c[aj][1], dz = zi - c[aj][2];
            if (dx * dx + dy * dy + dz * dz < 0.25) { bad[k] = 1; break; }
          }
        }
      }
    }
    for (int t = 0; t < nTouched; ++t) stdPos[touched[t]] = -1;
  }

  for (size_t ei = 0; ei < p.bonds.size(); ++ei) {
    const int a = p.bonds[ei].first, b = p.bonds[ei].second;
    if (p.elemCode[a] == EL_S && p.elemCode[b] == EL_S) badSulfur += outside(a, b, {1.8, 2.25});
    if (p.isLigand[p.resOf[a]] || p.isLigand[p.resOf[b]] || bondCovered[ei]) continue;
    if (outside(a, b, windowCode(p.elemCode[a], p.elemCode[b]))) bad[p.resOf[a]] = bad[p.resOf[b]] = 1;
  }
  for (size_t k = 0; k < p.spans.size(); ++k) if (!p.isLigand[k]) badSidechain += bad[k];

  const int n = (int)c.size();
  const int* const bOff = p.bondOff.data();
  const int* const bNbr = p.bondNbr.data();
  auto isBonded = [&](int u, int v) -> bool {
    if (u > v) std::swap(u, v);
    for (int i = bOff[u], e = bOff[u + 1]; i < e; ++i) if (bNbr[i] == v) return true;
    return false;
  };

  // Atom flags: bit 0 = protein, bit 1 = eligible, bit 2 = cys SG sulfur.
  std::vector<uint8_t> atomFlags((size_t)n, 0);
  const uint64_t bbBitMask = (1ULL << tbl.idN) | (1ULL << tbl.idCA) | (1ULL << tbl.idC) |
                             (1ULL << tbl.idO) | (1ULL << tbl.idOXT);
  for (int a = 0; a < n; ++a) {
    const int r = p.resOf[a], si = p.stdIdx[r];
    uint8_t fl = 0;
    if (!p.isLigand[r]) {
      fl |= 1u;
      const uint16_t nid = p.nameId[a];
      const bool notBbOxt = (nid == StdTables::NONE) || (((1ULL << nid) & bbBitMask) == 0);
      const bool inRef = (si < 0) || (nid != StdTables::NONE && ((tbl.refAtomMask[si] >> nid) & 1ULL));
      if (notBbOxt && inRef) fl |= 2u;
    }
    if (p.isCysSg[a]) fl |= 4u;
    atomFlags[(size_t)a] = fl;
  }

  std::vector<int> inferred((size_t)n, 0), neighbors((size_t)n, 0), partners((size_t)n, 0);
  std::vector<Pair> pendingCysClashes;

  auto handlePair = [&](int u, int v, int ru, int rv, int chu, int chv,
                        uint8_t flu, uint8_t flv, ElemCode eu, ElemCode ev, double d) {
    const bool bond = isBonded(u, v);
    const bool pp = (flu & flv & 1u) != 0;
    if (pp) {
      if (d < 1.0) ++withinClashes;
      if (d <= 1.9 * 1.9) { ++inferred[u]; ++inferred[v]; }
      if (d <= 4.0) {
        ++neighbors[u]; ++neighbors[v];
      } else if (bond) {
        const double wHi = windowCode(eu, ev).second;
        if (wHi > 2.0 && d <= wHi * wHi) { ++neighbors[u]; ++neighbors[v]; }
      }
    }
    const bool diffRes = (ru != rv);
    const bool cysPair = ((flu & flv & 4u) != 0) && diffRes && d >= 1.8 * 1.8;
    if (cysPair) { ++partners[u]; ++partners[v]; }
    if (diffRes && !bond && d < 4.0) {
      if (cysPair) {
        pendingCysClashes.push_back({u, v});
      } else if (chu == chv) {
        if ((flu & flv & 2u) != 0) ++sameChainClashes;
      } else {
        ++crossChainClashes;
      }
    }
  };

  if (n > 0) {
    double minX = std::floor(c[0][0] / 2.25), maxX = minX;
    double minY = std::floor(c[0][1] / 2.25), maxY = minY;
    double minZ = std::floor(c[0][2] / 2.25), maxZ = minZ;
    for (int a = 1; a < n; ++a) {
      const double cx = std::floor(c[a][0] / 2.25);
      const double cy = std::floor(c[a][1] / 2.25);
      const double cz = std::floor(c[a][2] / 2.25);
      if (cx < minX) minX = cx; else if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy; else if (cy > maxY) maxY = cy;
      if (cz < minZ) minZ = cz; else if (cz > maxZ) maxZ = cz;
    }
    const bool fitsDenseRange = (minX >= -1e9 && maxX <= 1e9 && minY >= -1e9 && maxY <= 1e9 && minZ >= -1e9 && maxZ <= 1e9);
    const int64_t dx = fitsDenseRange ? (int64_t)(maxX - minX) + 1 : 0;
    const int64_t dy = fitsDenseRange ? (int64_t)(maxY - minY) + 1 : 0;
    const int64_t dz = fitsDenseRange ? (int64_t)(maxZ - minZ) + 1 : 0;
    const int64_t maxDense = std::min<int64_t>(2000000, std::max<int64_t>(131072, (int64_t)n * 32));
    const bool useDense = fitsDenseRange && dx > 0 && dy > 0 && dz > 0 &&
                          dx <= maxDense && dy <= maxDense / dx && dz <= maxDense / (dx * dy);
    if (useDense) {
      // Dense 3D CSR grid with contiguous SoA arrays and 13-half-shell (<= 5 z-strip ranges) traversal.
      const int nCells = (int)(dx * dy * dz);
      const int iDx = (int)dx, iDy = (int)dy, iDz = (int)dz;
      const int64_t ox0 = (int64_t)minX, oy0 = (int64_t)minY, oz0 = (int64_t)minZ;
      std::vector<int> atomCid((size_t)n);
      std::vector<int> cellOff((size_t)nCells + 1, 0);
      for (int a = 0; a < n; ++a) {
        const int ix = (int)((int64_t)std::floor(c[a][0] / 2.25) - ox0);
        const int iy = (int)((int64_t)std::floor(c[a][1] / 2.25) - oy0);
        const int iz = (int)((int64_t)std::floor(c[a][2] / 2.25) - oz0);
        const int cid = (ix * iDy + iy) * iDz + iz;
        atomCid[(size_t)a] = cid;
        ++cellOff[(size_t)cid + 1];
      }
      for (int cid = 0; cid < nCells; ++cid) cellOff[(size_t)cid + 1] += cellOff[(size_t)cid];
      std::vector<int> writePtr(cellOff.begin(), cellOff.begin() + nCells);
      std::vector<double> px((size_t)n), py((size_t)n), pz((size_t)n);
      std::vector<int> origAt((size_t)n), rOf((size_t)n), chOf((size_t)n);
      std::vector<uint8_t> flOf((size_t)n);
      std::vector<ElemCode> elOf((size_t)n);
      for (int a = 0; a < n; ++a) {
        const int pos = writePtr[(size_t)atomCid[(size_t)a]]++;
        px[pos] = c[a][0]; py[pos] = c[a][1]; pz[pos] = c[a][2];
        origAt[pos] = a; rOf[pos] = p.resOf[a]; chOf[pos] = p.chain[a];
        flOf[pos] = atomFlags[(size_t)a]; elOf[pos] = p.elemCode[a];
      }
      const double* const X = px.data();
      const double* const Y = py.data();
      const double* const Z = pz.data();
      const int* const AT = origAt.data();
      const int* const RS = rOf.data();
      const int* const CH = chOf.data();
      const uint8_t* const FL = flOf.data();
      const ElemCode* const EL = elOf.data();
      const int* const CO = cellOff.data();
      constexpr double R2 = 2.25 * 2.25;

      auto pairSlice = [&](int i, int jBeg, int jEnd) {
        const double xi = X[i], yi = Y[i], zi = Z[i];
        const int u = AT[i], ru = RS[i], chu = CH[i];
        const uint8_t flu = FL[i];
        const ElemCode eu = EL[i];
        for (int j = jBeg; j < jEnd; ++j) {
          const double ddx = xi - X[j], ddy = yi - Y[j], ddz = zi - Z[j];
          const double d2 = ddx * ddx + ddy * ddy + ddz * ddz;
          if (d2 <= R2) handlePair(u, AT[j], ru, RS[j], chu, CH[j], flu, FL[j], eu, EL[j], d2);
        }
      };

      for (int ix = 0; ix < iDx; ++ix) {
        const int rowX = ix * iDy;
        for (int iy = 0; iy < iDy; ++iy) {
          const int rowXY = (rowX + iy) * iDz;
          for (int iz = 0; iz < iDz; ++iz) {
            const int cid = rowXY + iz;
            const int beg = CO[cid], end = CO[cid + 1];
            if (beg == end) continue;
            // 1. Same cell (upper triangle)
            for (int i = beg; i < end; ++i) pairSlice(i, i + 1, end);
            // 2. Forward 13-half-shell merged into <= 5 contiguous z-strip slices
            const int zLo = iz > 0 ? iz - 1 : 0;
            const int zHi = iz + 1 < iDz ? iz + 1 : iDz - 1;
            int sBeg[5], sEnd[5], nS = 0;
            if (iz + 1 < iDz) {
              const int b = CO[cid + 1], e = CO[cid + 2];
              if (b < e) { sBeg[nS] = b; sEnd[nS] = e; ++nS; }
            }
            if (iy + 1 < iDy) {
              const int base = (rowX + iy + 1) * iDz;
              const int b = CO[base + zLo], e = CO[base + zHi + 1];
              if (b < e) { sBeg[nS] = b; sEnd[nS] = e; ++nS; }
            }
            if (ix + 1 < iDx) {
              const int nRowX = (ix + 1) * iDy;
              const int yLo = iy > 0 ? iy - 1 : 0;
              const int yHi = iy + 1 < iDy ? iy + 1 : iDy - 1;
              for (int ny = yLo; ny <= yHi; ++ny) {
                const int base = (nRowX + ny) * iDz;
                const int b = CO[base + zLo], e = CO[base + zHi + 1];
                if (b < e) { sBeg[nS] = b; sEnd[nS] = e; ++nS; }
              }
            }
            for (int s = 0; s < nS; ++s)
              for (int i = beg; i < end; ++i) pairSlice(i, sBeg[s], sEnd[s]);
          }
        }
      }
    } else {
      // Exact double-cell open-addressed hash fallback for giant coordinate spans (> 2M cells or |coord| > 1e9).
      struct Cell {
        double x, y, z;
        bool operator==(const Cell& o) const { return x == o.x && y == o.y && z == o.z; }
      };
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
      std::vector<Cell> atomCell((size_t)n);
      std::vector<int> nextAtom((size_t)n, -1);
      for (int a = 0; a < n; ++a) {
        Cell cell{normZero(std::floor(c[a][0] / 2.25)), normZero(std::floor(c[a][1] / 2.25)),
                  normZero(std::floor(c[a][2] / 2.25))};
        atomCell[(size_t)a] = cell;
        size_t s = hashCell(cell) & mask;
        while (table[s].used && !(table[s].key == cell)) s = (s + 1) & mask;
        if (!table[s].used) { table[s].key = cell; table[s].used = 1; }
        nextAtom[(size_t)a] = table[s].head;
        table[s].head = a;
      }
      for (int a = 0; a < n; ++a) {
        const Cell& at = atomCell[(size_t)a];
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
              for (int b = table[s].head; b != -1; b = nextAtom[(size_t)b]) {
                if (b <= a) continue;
                const double d2 = distance2(c, a, b);
                if (d2 <= 2.25 * 2.25)
                  handlePair(a, b, p.resOf[a], p.resOf[b], p.chain[a], p.chain[b],
                             atomFlags[(size_t)a], atomFlags[(size_t)b], p.elemCode[a], p.elemCode[b], d2);
              }
            }
      }
    }
  }

  // Deferred CYS-CYS disulfide clash resolution (exact parity with 2-pass partners counting).
  for (auto [u, v] : pendingCysClashes) {
    if (partners[u] == 1 && partners[v] == 1) continue;
    if (p.chain[u] == p.chain[v]) {
      if ((atomFlags[(size_t)u] & atomFlags[(size_t)v] & 2u) != 0) ++sameChainClashes;
    } else {
      ++crossChainClashes;
    }
  }

  for (int a = 0; a < n; ++a) {
    valenceExceeded += inferred[a] > maxValenceCode(p.elemCode[a]);
    isolatedAtoms += ((atomFlags[(size_t)a] & 1u) != 0) && neighbors[a] == 0;
  }
  return makeStats();
}

inline Json check(const Json& data, const std::vector<Point>& coordinates, const std::string& mode) {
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
  Protein p(data);
  if (p.idx.empty()) return result;
  const auto* namesNode = data.get("names");
  if (!namesNode || !namesNode->isArray() || coordinates.size() != namesNode->a.size())
    throw std::runtime_error("Physicality coordinates do not match the expected topology");
  std::vector<Point> selected;
  selected.reserve(p.idx.size());
  for (int i : p.idx) selected.push_back(coordinates.at(i));
  auto stats = geometry(p, selected);
  const auto graph = topology(p);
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

}  // namespace lf::bioemu2::physicality

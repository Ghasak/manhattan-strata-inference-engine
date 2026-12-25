#pragma once
// I-021 (ours): cost gate for copy (suffix lookup) drafts next to MTP drafts. Pure host logic, unit-tested in
// nc_unit_test.cpp (test_lookup_gate). Each decode step the engine can verify either the MTP drafts or a copy of text
// that already appears in the chat (lookup). A lookup step verifies up to 6 rows, which reads more experts, so it only
// pays when the copy is likely right. The gate keeps (a) the measured wall time of each step kind per verify-row count
// and (b) a decayed per-token acceptance rate for MTP and for lookup by match-length bucket, and picks the option with
// the most expected tokens per millisecond. Acceptance changes only which tokens are drafted; the verify pass keeps the
// output exact (greedy) or exactly distributed (speculative sampling). STRATA_NC_LOOKUP_GATE=0: old behaviour.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>

struct NcLookupGate {
    static constexpr int MAXR = 7;      // verify rows 1..6
    static constexpr int MTP = 4;       // index of the MTP acceptance counters
    double cost_ms[2][MAXR] = {};       // step wall time EMA: [0] MTP / plain step, [1] lookup step; by verify rows
    bool   have[2][MAXR] = {};
    double succ[5] = {}, tot[5] = {};   // decayed accepted / tried draft tokens: [0..3] lookup by bucket, [4] MTP
    int    probe[4] = {};               // steps the gate said "MTP" since the last lookup try, per bucket
    int    bucket = 0;                  // bucket of the last pick
    int    last_kind = -1, last_rows = 0;
    std::chrono::steady_clock::time_point last_start{};

    static bool enabled() {
        static const bool on = [] {
            const char* e = std::getenv("STRATA_NC_LOOKUP_GATE");
            return !(e != nullptr && e[0] == '0');
        }();
        return on;
    }
    static int bucket_of(int match_len) { return match_len >= 24 ? 3 : match_len >= 12 ? 2 : match_len >= 6 ? 1 : 0; }

    // Per-token acceptance with a weak prior (2 tokens' worth): long copies start trusted, short ones less.
    double p(int i) const {
        static const double p0[5] = {0.50, 0.65, 0.80, 0.90, 0.60};
        return (succ[i] + 2.0 * p0[i]) / (tot[i] + 2.0);
    }
    // A draft run stops at the first rejected token: `accepted` successes and one failure if it stopped early.
    void observe(int i, int drafted, int accepted) {
        if (drafted <= 0) return;
        const int fails = accepted < drafted ? 1 : 0;
        succ[i] = 0.97 * succ[i] + accepted;
        tot[i]  = 0.97 * tot[i] + accepted + fails;
    }
    // Expected tokens of one step with k drafts of per-token acceptance p (+1: the bonus or the correction token).
    static double expect(double pt, int k) {
        double e = 1.0, pk = 1.0;
        for (int i = 0; i < k; ++i) { pk *= pt; e += pk; }
        return e;
    }
    // Measured cost; an unmeasured (kind, rows) is guessed from the nearest measured one (sqrt growth with rows).
    double cost(int kind, int rows) const {
        rows = std::clamp(rows, 1, MAXR - 1);
        if (have[kind][rows]) return cost_ms[kind][rows];
        for (int pass = 0; pass < 2; ++pass) {
            const int k = pass == 0 ? kind : 1 - kind;
            for (int d = 1; d < MAXR; ++d) {
                for (int r : {rows - d, rows + d}) {
                    if (r >= 1 && r < MAXR && have[k][r]) return cost_ms[k][r] * std::sqrt((double)rows / (double)r);
                }
            }
        }
        return 10.0 * std::sqrt((double)rows);
    }
    // How many of the `ln` offered lookup tokens to verify; 0 = take the MTP step (mtp_depth drafts, 0 = plain step).
    int pick(int ln, int match_len, int mtp_depth, int min_n) {
        bucket = bucket_of(match_len);
        const double rate_m = expect(mtp_depth > 0 ? p(MTP) : 0.0, std::max(0, mtp_depth)) / cost(0, 1 + std::max(0, mtp_depth));
        double best = rate_m;
        int best_n = 0;
        const double pl = p(bucket);
        for (int k = std::max(1, min_n); k <= ln && k + 1 < MAXR; ++k) {
            const double r = expect(pl, k) / cost(1, k + 1);
            if (r > best) { best = r; best_n = k; }
        }
        if (best_n == 0) {
            if (++probe[bucket] >= 16) { probe[bucket] = 0; best_n = std::min(ln, MAXR - 2); }   // keep measuring
        } else {
            probe[bucket] = 0;
        }
        return best_n;
    }
    // Step timing: the time from one step's start to the next step's start is charged to the earlier step's kind.
    void step_begin(std::chrono::steady_clock::time_point now) {
        if (last_kind >= 0) {
            const double ms = std::chrono::duration<double, std::milli>(now - last_start).count();
            if (ms > 0.0 && ms < 400.0) {   // a longer gap = a new request or host work, not a decode step
                double& c = cost_ms[last_kind][last_rows];
                c = have[last_kind][last_rows] ? 0.9 * c + 0.1 * ms : ms;
                have[last_kind][last_rows] = true;
            }
        }
        last_kind = -1;
        last_start = now;
    }
    void step_end(int kind, int rows) { last_kind = kind; last_rows = std::clamp(rows, 1, MAXR - 1); }
    void forget_timing() { last_kind = -1; }
};

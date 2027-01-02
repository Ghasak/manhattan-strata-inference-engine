// src/spec/stop_iso_test.cpp - the learned MTP stop rule (spec/stop_iso.hpp) and its window_rule.hpp branch.
//
// The rule (STRATA_MTP_STOP_ISO=<tables file>, opt-in, off by default): draft d of an MTP chain is kept while
// S(d) = prod_{i<d} iso_q(q_i) * iso_p1(p1_d) >= theta; the first draft below theta ends the chain.
// Tested: 1. window() over the argmax-draft probabilities (q == p1); 2. Chain::keep() before Chain::drew() (a decision
// never reads the draft it decides about); 3. the tables loader + pick() ranges + the theta override; 4. the
// window_rule.hpp branch returns the same window for the same inputs.
#include "strata/spec/stop_iso.hpp"
#include "strata/spec/window_rule.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace strata::spec;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static stop_iso::Set linear_set(float theta) {
    stop_iso::Set s;
    s.theta = theta;
    s.q.x = {0.0f, 1.0f}; s.q.y = {0.0f, 1.0f};
    s.p1.x = {0.0f, 1.0f}; s.p1.y = {0.0f, 1.0f};
    return s;
}

int main() {
    // 1. window(): draft d kept while prod_{i<d} q_i * p1_d >= theta (q == p1 for argmax drafts)
    {
        const stop_iso::Set s = linear_set(0.5f);
        const float p_hi[3] = {0.9f, 0.9f, 0.9f};
        CHECK(stop_iso::window(s, p_hi, 0, 3, 4) == 4);   // 0.9, 0.81, 0.729 all >= 0.5
        const float p_stop[3] = {0.4f, 0.9f, 0.9f};
        CHECK(stop_iso::window(s, p_stop, 0, 3, 4) == 1); // 0.4 < 0.5: no draft kept
        const float p_two[3] = {0.9f, 0.5f, 0.9f};
        CHECK(stop_iso::window(s, p_two, 0, 3, 4) == 2);  // 0.9 kept; 0.45 < 0.5 stops draft 2
        CHECK(stop_iso::window(s, p_hi, 0, 3, 2) == 2);   // cap_rows bounds the window
        CHECK(stop_iso::window(s, p_hi, 1, 2, 4) == 3);   // from = 1: two drafts available -> T = 3
        CHECK(stop_iso::window(s, p_hi, 0, 0, 4) == 1);   // no draft available: one row
    }

    // 2. Chain::keep() before Chain::drew(): the decision about draft d never reads the token drawn at d
    {
        stop_iso::Set s = linear_set(0.5f);
        stop_iso::Chain c(&s);
        CHECK(c.keep(0.9f)); c.drew(0.9f);
        CHECK(c.keep(0.9f)); c.drew(0.9f);
        CHECK(c.keep(0.9f)); c.drew(0.9f);
        c.drew(0.1f);                    // the survival becomes 0.729 * 0.1: the NEXT draft is below theta
        CHECK(!c.keep(0.9f));
        stop_iso::Chain off(nullptr);
        CHECK(off.keep(0.0f));           // off: the engine's own rule
    }

    // 3. load() a tables file, pick() by sampling ranges, theta override, bad file rejected
    {
        const std::string path = "/tmp/stop_iso_test_table.txt";
        std::FILE* f = std::fopen(path.c_str(), "w");
        CHECK(f != nullptr);
        if (f != nullptr) {
            std::fprintf(f, "stop_iso 1\n"
                            "set greedy theta 0.5 temp 0 0\n"
                            "x 0 1\nq 0 1\np1 0 1\n"
                            "set chat theta 0.375 temp 0.001 1e+09 top_p 0.9 0.99\n"
                            "x 0 0.5 1\nq 0 0.5 1\np1 0 0.25 1\n"
                            "set other theta 0.25 temp 0.5 0.8\n"
                            "x 0 1\nq 0 1\np1 0 1\n");
            std::fclose(f);
            stop_iso::Rule r;
            std::string err;
            CHECK(stop_iso::load(path, r, err));
            CHECK(r.on() && r.sets.size() == 3);
            const stop_iso::Set* g = r.pick(0.0f);
            CHECK(g != nullptr && g->name == "greedy");
            const stop_iso::Set* c = r.pick(1.0f, 0.95f, 20.0f);
            CHECK(c != nullptr && c->name == "chat");
            CHECK(r.pick(1.0f, 0.8f, 20.0f) == nullptr);   // chat needs top_p 0.9..0.99; nothing else holds temp 1.0
            const stop_iso::Set* o = r.pick(0.7f);
            CHECK(o != nullptr && o->name == "other");
            r.set_theta(0.2f);
            CHECK(std::fabs(r.sets[0].theta - 0.2f) < 1e-6f && std::fabs(r.sets[1].theta - 0.2f) < 1e-6f);
            r.set_theta(0.0f);                              // <= 0 leaves them
            CHECK(std::fabs(r.sets[0].theta - 0.2f) < 1e-6f);
            stop_iso::Rule bad;
            CHECK(!stop_iso::load("/tmp/stop_iso_no_such_file.txt", bad, err));
            CHECK(!bad.on());
        }
    }

    // 4. the window_rule.hpp branch: with a set on the request, choose_window uses stop_iso::window over dprob
    {
        stop_iso::Set s = linear_set(0.5f);
        std::vector<float> p = {0.9f, 0.9f, 0.9f};
        WindowRuleIn wr;
        wr.use_mtp = true; wr.draft_on = true; wr.df2_active = false; wr.spec_cost = true; wr.first_window = false;
        wr.chain_rows = 3; wr.cap = 4; wr.start = 4; wr.spec_min_p = 0.0; wr.dprob = p.data(); wr.iso = &s;
        CHECK(choose_window(wr) == 4);        // iso wins over the cost rule's chain_rows (3): all three drafts kept
        wr.cap = 3;
        CHECK(choose_window(wr) == 3);        // capped at S_mtp
        wr.iso = nullptr;
        CHECK(choose_window(wr) == 3);        // no set: the cost rule's chain_rows (3)
        p = {0.4f, 0.9f, 0.9f};
        wr.iso = &s; wr.cap = 4; wr.chain_rows = 3;
        CHECK(choose_window(wr) == 1);        // 0.4 < theta: one row
    }

    if (fails != 0) { std::fprintf(stderr, "stop_iso_test: %d FAILED\n", fails); return 1; }
    std::printf("stop_iso_test: all ok\n");
    return 0;
}

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <omp.h>
#include <atomic>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/FaissException.h>

using namespace faiss;

namespace {

// While armed, distances_batch() throws, as ZmqDistanceComputer does when a
// fetch fails during the graph traversal.
struct ThrowingDC : DistanceComputer {
    std::unique_ptr<DistanceComputer> basedis;
    const std::atomic<bool>& armed;

    ThrowingDC(DistanceComputer* basedis, const std::atomic<bool>& armed)
            : basedis(basedis), armed(armed) {}

    void set_query(const float* x) override {
        basedis->set_query(x);
    }

    float operator()(idx_t i) override {
        return (*basedis)(i);
    }

    void distances_batch(
            const std::vector<idx_t>& ids,
            std::vector<float>& distances_out) override {
        if (armed) {
            FAISS_THROW_MSG("injected fetch failure");
        }
        basedis->distances_batch(ids, distances_out);
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return basedis->symmetric_dis(i, j);
    }
};

struct ThrowingStorage : IndexFlatL2 {
    using IndexFlatL2::IndexFlatL2;
    std::atomic<bool> armed{false};

    DistanceComputer* get_distance_computer() const override {
        return new ThrowingDC(IndexFlatL2::get_distance_computer(), armed);
    }
};

struct ScopedOmpThreads {
    const int saved = omp_get_max_threads();
    explicit ScopedOmpThreads(int n) {
        omp_set_num_threads(n);
    }
    ~ScopedOmpThreads() {
        omp_set_num_threads(saved);
    }
};

} // namespace

TEST(OMPExceptionSafety, hnsw_search_loop_multithread) {
    const int d = 8, nb = 1000, nq = 64, k = 10;
    // A batch of queries makes hnsw_search run its loop on several threads.
    ScopedOmpThreads omp_guard(4);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u;
    std::vector<float> xb(nb * d), xq(nq * d);
    for (auto& v : xb) {
        v = u(rng);
    }
    for (auto& v : xq) {
        v = u(rng);
    }

    ThrowingStorage storage(d);
    IndexHNSW index(&storage, 16);
    index.add(nb, xb.data());

    // The reference comes from this index before it ever threw: a second
    // index would not do, as a multi-threaded build can give another graph.
    std::vector<float> ref_distances(nq * k);
    std::vector<idx_t> ref_labels(nq * k);
    index.search(nq, xq.data(), k, ref_distances.data(), ref_labels.data());

    storage.armed = true;
    std::vector<float> distances(nq * k);
    std::vector<idx_t> labels(nq * k);
    try {
        index.search(nq, xq.data(), k, distances.data(), labels.data());
        ADD_FAILURE() << "search did not throw";
    } catch (const FaissException& e) {
        EXPECT_NE(
                std::string(e.what()).find("injected fetch failure"),
                std::string::npos)
                << e.what();
    }

    storage.armed = false;
    std::vector<float> after_distances(nq * k);
    std::vector<idx_t> after_labels(nq * k);
    index.search(nq, xq.data(), k, after_distances.data(), after_labels.data());
    EXPECT_EQ(ref_labels, after_labels);
    EXPECT_EQ(ref_distances, after_distances);
}

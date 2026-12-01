// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2018-2026 Ryan N. Lichtenwalter

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <mrmr/attribute_information.hpp>
#include <mrmr/dataset.hpp>
#include <mrmr/dataset_view.hpp>
#include <mrmr/matrix.hpp>
#include <mrmr/missing.hpp>
#include <mrmr/mrmr.hpp>
#ifdef MRMR_HAS_CONTINUOUS
#include <mrmr/continuous_dataset.hpp>
#include <mrmr/mixed_dataset.hpp>
#endif
#include <mrmr/mrmre.hpp>

using Catch::Matchers::ContainsSubstring;

// ============================================================================
// attribute_information tests
// ============================================================================

TEST_CASE("attribute_information num_values", "[attribute_information]") {
  using value = unsigned char;
  std::array<value, 16> a = {0, 0, 0, 1, 1, 1, 0, 2, 2, 2, 1, 1, 0, 1, 1, 2};
  attribute_information<value> ai(std::cbegin(a), std::cend(a));
  REQUIRE(ai.num_values() == 3);
}

TEST_CASE("attribute_information entropy", "[attribute_information]") {
  using value = unsigned char;
  std::array<value, 16> a = {0, 0, 0, 1, 1, 1, 0, 2, 2, 2, 1, 1, 0, 1, 1, 2};
  attribute_information<value> ai(std::cbegin(a), std::cend(a));
  REQUIRE_THAT(ai.entropy(), Catch::Matchers::WithinRel(1.546179691947, 1e-10));
}

TEST_CASE("attribute_information marginal_probability", "[attribute_information]") {
  using value = unsigned char;
  std::array<value, 16> a = {0, 0, 0, 1, 1, 1, 0, 2, 2, 2, 1, 1, 0, 1, 1, 2};
  attribute_information<value> ai(std::cbegin(a), std::cend(a));
  REQUIRE(ai.marginal_probability(0) == 5.0 / 16.0);
  REQUIRE(ai.marginal_probability(1) == 7.0 / 16.0);
  REQUIRE(ai.marginal_probability(2) == 4.0 / 16.0);
}

// ============================================================================
// matrix tests
// ============================================================================

TEST_CASE("matrix element access", "[matrix]") {
  matrix<double> m(2, 3);
  m(0, 0) = 0.0;
  m(0, 1) = 0.1;
  m(0, 2) = 0.2;
  m(1, 0) = 1.0;
  m(1, 1) = 1.1;
  m(1, 2) = 1.2;

  REQUIRE(m(0, 0) == 0.0);
  REQUIRE(m(0, 1) == 0.1);
  REQUIRE(m(0, 2) == 0.2);
  REQUIRE(m(1, 0) == 1.0);
  REQUIRE(m(1, 1) == 1.1);
  REQUIRE(m(1, 2) == 1.2);
}

TEST_CASE("matrix output operator", "[matrix]") {
  matrix<double> m(2, 3);
  m(0, 0) = 0.0;
  m(0, 1) = 0.1;
  m(0, 2) = 0.2;
  m(1, 0) = 1.0;
  m(1, 1) = 1.1;
  m(1, 2) = 1.2;

  std::stringstream ss;
  ss << m;
  REQUIRE(ss.str() == "0\t0.1\t0.2\n1\t1.1\t1.2\n");
}

TEST_CASE("matrix input operator", "[matrix]") {
  matrix<double> m(2, 3);
  m(0, 0) = 0.0;
  m(0, 1) = 0.1;
  m(0, 2) = 0.2;
  m(1, 0) = 1.0;
  m(1, 1) = 1.1;
  m(1, 2) = 1.2;

  std::stringstream ss;
  ss << m;
  matrix<double> n;
  ss >> n;
  REQUIRE(m == n);
}

TEST_CASE("matrix transpose", "[matrix]") {
  matrix<double> m(2, 3);
  m(0, 0) = 0.0;
  m(0, 1) = 0.1;
  m(0, 2) = 0.2;
  m(1, 0) = 1.0;
  m(1, 1) = 1.1;
  m(1, 2) = 1.2;

  matrix<double> t = m.transpose();
  REQUIRE(t(0, 0) == 0.0);
  REQUIRE(t(0, 1) == 1.0);
  REQUIRE(t(1, 0) == 0.1);
  REQUIRE(t(1, 1) == 1.1);
  REQUIRE(t(2, 0) == 0.2);
  REQUIRE(t(2, 1) == 1.2);
}

// ============================================================================
// dataset tests
// ============================================================================

TEST_CASE("dataset I/O roundtrip", "[dataset]") {
  std::string str("class\tattr1\tattr2\n0\t0\t1\n0\t1\t1\n0\t0\t0\n1\t1\t1\n1\t0\t1\n1\t1\t1\n");
  std::stringstream input_ss(str);
  dataset<unsigned char> ds(input_ss, dataset<unsigned char>::ROUND);

  std::stringstream output_ss;
  output_ss << ds;
  REQUIRE(str == output_ss.str());
}

TEST_CASE("dataset attribute_entropy", "[dataset]") {
  std::string str("class\tattr1\tattr2\n0\t0\t1\n0\t1\t1\n0\t0\t0\n1\t1\t1\n1\t0\t1\n1\t1\t1\n");
  std::stringstream input_ss(str);
  dataset<unsigned char> ds(input_ss, dataset<unsigned char>::ROUND);

  REQUIRE(ds.attribute_entropy(0) == 1.0);
  REQUIRE(ds.attribute_entropy(1) == 1.0);
  REQUIRE_THAT(ds.attribute_entropy(2), Catch::Matchers::WithinRel(0.650022421648, 1e-10));
}

TEST_CASE("dataset mutual_information", "[dataset]") {
  std::string str("class\tattr1\tattr2\n0\t0\t1\n0\t1\t1\n0\t0\t0\n1\t1\t1\n1\t0\t1\n1\t1\t1\n");
  std::stringstream input_ss(str);
  dataset<unsigned char> ds(input_ss, dataset<unsigned char>::ROUND);

  REQUIRE_THAT(ds.mutual_information(0, 1), Catch::Matchers::WithinRel(0.0817042, 1e-5));
  REQUIRE_THAT(ds.mutual_information(0, 2), Catch::Matchers::WithinRel(0.1908745, 1e-5));
}

// ============================================================================
// mRMR algorithm tests
// ============================================================================

TEST_CASE("mrmr cached vs on-the-fly produce identical rankings", "[mrmr]") {
  std::string str("class\tattr1\tattr2\n0\t0\t1\n0\t1\t1\n0\t0\t0\n1\t1\t1\n1\t0\t1\n1\t1\t1\n");
  std::stringstream ss1(str);
  dataset<unsigned char> ds(ss1, dataset<unsigned char>::ROUND);

  // Run with cache (threshold high enough to include all attributes)
  auto result_cached = mrmr(ds, 0, nullptr, 10000);
  // Run without cache (threshold = 0 forces on-the-fly)
  auto result_onthefly = mrmr(ds, 0, nullptr, 0);

  REQUIRE(std::get<0>(result_cached) == std::get<0>(result_onthefly));
  REQUIRE(std::get<1>(result_cached) == std::get<1>(result_onthefly));
  REQUIRE(std::get<2>(result_cached) == std::get<2>(result_onthefly));
  for (std::size_t i = 0; i < std::get<5>(result_cached).size(); ++i) {
    if (std::isnan(std::get<5>(result_cached)[i])) {
      REQUIRE(std::isnan(std::get<5>(result_onthefly)[i]));
    } else {
      REQUIRE(std::get<5>(result_cached)[i] == std::get<5>(result_onthefly)[i]);
    }
  }
}

TEST_CASE("mrmr with all-constant attributes", "[mrmr]") {
  // All non-class attributes have zero entropy (constant values)
  std::vector<unsigned char> data = {0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1};
  dataset<unsigned char> ds(data, 4, 3, false, {"class", "const1", "const2"},
                            dataset<unsigned char>::ROUND);

  auto result = mrmr(ds, 0);
  auto &ranks = std::get<0>(result);
  auto &indices = std::get<1>(result);

  // Rank 0 is the class attribute
  REQUIRE(ranks[0] == 0);
  REQUIRE(indices[0] == 0);

  // All non-class attributes should appear exactly once
  REQUIRE(ranks.size() == 3);

  // No duplicate ranks
  std::vector<std::size_t> sorted_ranks(ranks.begin(), ranks.end());
  std::ranges::sort(sorted_ranks);
  for (std::size_t i = 1; i < sorted_ranks.size(); ++i) {
    REQUIRE(sorted_ranks[i] != sorted_ranks[i - 1]);
  }
}

TEST_CASE("mrmr callback receives all ranks", "[mrmr]") {
  std::string str("class\tattr1\tattr2\n0\t0\t1\n0\t1\t1\n0\t0\t0\n1\t1\t1\n1\t0\t1\n1\t1\t1\n");
  std::stringstream ss(str);
  dataset<unsigned char> ds(ss, dataset<unsigned char>::ROUND);

  std::size_t callback_count = 0;
  auto result = mrmr(ds, 0,
                     [&callback_count](std::size_t, std::size_t, std::string const &, double,
                                       double, double) { ++callback_count; });

  REQUIRE(callback_count == ds.num_attributes());
  REQUIRE(std::get<0>(result).size() == ds.num_attributes());
}

TEST_CASE("triangular_mi_cache symmetry", "[mrmr]") {
  std::string str("class\tattr1\tattr2\n0\t0\t1\n0\t1\t1\n0\t0\t0\n1\t1\t1\n1\t0\t1\n1\t1\t1\n");
  std::stringstream ss(str);
  dataset<unsigned char> ds(ss, dataset<unsigned char>::ROUND);

  std::vector<std::size_t> indices = {0, 1, 2};
  triangular_mi_cache<dataset<unsigned char>> cache(ds, indices);

  // MI(a,b) == MI(b,a)
  REQUIRE(cache.get(0, 1) == cache.get(1, 0));
  REQUIRE(cache.get(0, 2) == cache.get(2, 0));
  REQUIRE(cache.get(1, 2) == cache.get(2, 1));

  // MI(a,a) == 0
  REQUIRE(cache.get(0, 0) == 0.0);
  REQUIRE(cache.get(1, 1) == 0.0);

  // Cache matches on-the-fly computation
  REQUIRE(cache.get(0, 1) == ds.mutual_information(0, 1));
  REQUIRE(cache.get(0, 2) == ds.mutual_information(0, 2));
  REQUIRE(cache.get(1, 2) == ds.mutual_information(1, 2));
}

// ============================================================================
// mRMRe ensemble tests
// ============================================================================

TEST_CASE("mrmre exhaustive produces multiple solutions", "[mrmre]") {
  std::string str("class\tattr1\tattr2\n0\t0\t1\n0\t1\t1\n0\t0\t0\n1\t1\t1\n1\t0\t1\n1\t1\t1\n");
  std::stringstream ss(str);
  dataset<unsigned char> ds(ss, dataset<unsigned char>::ROUND);

  auto result = mrmre(ds, 0, 2, 2, mrmre_method::EXHAUSTIVE);

  // Should produce 2 solutions (2 useful attributes = 2 possible seeds)
  REQUIRE(result.solutions.size() == 2);

  // Each solution should have 2 selected features
  REQUIRE(result.solutions[0].selected_indices.size() == 2);
  REQUIRE(result.solutions[1].selected_indices.size() == 2);

  // The two solutions should start with different features
  REQUIRE(result.solutions[0].selected_indices[0] != result.solutions[1].selected_indices[0]);

  // Consensus ranking should cover all non-class attributes
  REQUIRE(result.consensus_ranking.size() == ds.num_attributes());
  REQUIRE(result.feature_frequencies.size() == ds.num_attributes());
}

TEST_CASE("mrmre exhaustive consensus ranks frequent features first", "[mrmre]") {
  std::string str("class\tattr1\tattr2\n0\t0\t1\n0\t1\t1\n0\t0\t0\n1\t1\t1\n1\t0\t1\n1\t1\t1\n");
  std::stringstream ss(str);
  dataset<unsigned char> ds(ss, dataset<unsigned char>::ROUND);

  auto result = mrmre(ds, 0, 2, 2, mrmre_method::EXHAUSTIVE);

  // Both solutions select both useful features (just in different order)
  // so both attr1 and attr2 should have frequency 2
  // The class attribute (index 0) should have frequency 0
  REQUIRE(result.feature_frequencies[0] == 0);

  // The top consensus features should be the useful ones (frequency > 0)
  REQUIRE(result.feature_frequencies[result.consensus_ranking[0]] > 0);
}

TEST_CASE("mrmr on bootstrap view produces valid ranking", "[mrmre]") {
  std::string str("class\tattr1\tattr2\n0\t0\t1\n0\t1\t1\n0\t0\t0\n1\t1\t1\n1\t0\t1\n1\t1\t1\n");
  std::stringstream ss(str);
  dataset<unsigned char> ds(ss, dataset<unsigned char>::ROUND);

  std::mt19937 gen(42);
  auto view = dataset_view<unsigned char>::bootstrap(ds, gen);

  // Run mRMR on the view — should produce a valid ranking
  auto result = mrmr(view, 0);
  auto &ranks = std::get<0>(result);
  auto &indices = std::get<1>(result);

  REQUIRE(ranks.size() == view.num_attributes());
  REQUIRE(ranks[0] == 0);   // rank 0 is class
  REQUIRE(indices[0] == 0); // class attribute index
}

// ============================================================================
// Missing value tests
// ============================================================================

TEST_CASE("missing sentinel value", "[missing]") {
  REQUIRE(missing_sentinel<unsigned char>::value == 255);
  REQUIRE(is_missing<unsigned char>(255));
  REQUIRE(!is_missing<unsigned char>(0));
  REQUIRE(!is_missing<unsigned char>(254));
}

TEST_CASE("impute_mode replaces missing with most frequent value", "[missing]") {
  // 3 attributes, 5 instances, column-major
  // attr 0: [0, 1, 0, MISSING, 0]  → mode = 0
  // attr 1: [1, 1, 2, 2, MISSING]  → mode = 1 or 2 (first found)
  // attr 2: [3, 3, 3, 3, 3]        → no missing
  std::vector<unsigned char> data = {0, 1, 0, 255, 0, 1, 1, 2, 2, 255, 3, 3, 3, 3, 3};
  impute_mode(data.data(), 3, 5);

  REQUIRE(data[3] == 0);   // attr 0, inst 3: was missing → mode = 0
  REQUIRE(data[9] != 255); // attr 1, inst 4: was missing → imputed
  // attr 2 unchanged
  REQUIRE(data[10] == 3);
  REQUIRE(data[14] == 3);
}

TEST_CASE("impute_median replaces missing with lower median", "[missing]") {
  // attr 0: [0, 2, 4, MISSING, 6] → sorted non-missing = [0, 2, 4, 6]
  // Lower median for even count: index (4-1)/2 = 1 → value 2
  std::vector<unsigned char> data = {0, 2, 4, 255, 6};
  impute_median(data.data(), 1, 5);
  REQUIRE(data[3] == 2); // lower median of [0, 2, 4, 6]
}

TEST_CASE("impute_mean replaces missing with rounded mean", "[missing]") {
  // attr 0: [1, 2, 3, MISSING] → mean = 2.0, rounded = 2
  std::vector<unsigned char> data = {1, 2, 3, 255};
  impute_mean(data.data(), 1, 4);
  REQUIRE(data[3] == 2);
}

TEST_CASE("count_missing identifies missing values per attribute", "[missing]") {
  // attr 0: no missing, attr 1: 2 missing
  std::vector<unsigned char> data = {0, 1, 2, 3, 255, 1, 255, 3};
  auto counts = count_missing(data.data(), 2, 4);
  REQUIRE(counts[0] == 0);
  REQUIRE(counts[1] == 2);
}

// ============================================================================
// Input validation and value-domain tests
// ============================================================================

namespace {
// Two-column text dataset: column `a` takes each value in [first, last]
// once, column `b` alternates 0/1; `extra_row` is appended verbatim.
std::string sequential_column_dataset(int first, int last, std::string const &extra_row = "") {
  std::string str("a\tb\n");
  for (int i = first; i <= last; ++i) {
    str += std::to_string(i) + "\t" + std::to_string(i % 2) + "\n";
  }
  return str + extra_row;
}
} // namespace

TEST_CASE("attribute_information counts 256 distinct values", "[attribute_information]") {
  std::vector<unsigned char> values(256);
  std::iota(values.begin(), values.end(), static_cast<unsigned char>(0));
  attribute_information<unsigned char> ai(values.cbegin(), values.cend());
  REQUIRE(ai.num_values() == 256);
  REQUIRE_THAT(ai.entropy(), Catch::Matchers::WithinRel(8.0, 1e-12));
}

TEST_CASE("dataset accepts 255 distinct values and rejects 256", "[dataset]") {
  using ds_t = dataset<unsigned char>;

  SECTION("a range of 255 with few distinct values loads") {
    std::stringstream ss("a\n300\n555\n300\n");
    ds_t ds(ss, ds_t::ROUND);
    REQUIRE(ds(0, 0) == 0);
    REQUIRE(ds(0, 1) == 1);
    REQUIRE(ds(0, 2) == 0);
  }

  SECTION("raw values 0 and 255 are both data") {
    std::stringstream ss("a\n0\n255\n255\n");
    ds_t ds(ss, ds_t::ROUND);
    REQUIRE(ds(0, 0) == 0);
    REQUIRE(ds(0, 1) == 1);
    REQUIRE(ds(0, 2) == 1);
  }

  SECTION("255 distinct values away from zero load") {
    std::stringstream ss(sequential_column_dataset(300, 554));
    ds_t ds(ss, ds_t::ROUND);
    REQUIRE(ds.num_instances() == 255);
  }

  SECTION("256 distinct values away from zero are rejected") {
    std::stringstream ss(sequential_column_dataset(300, 555));
    REQUIRE_THROWS_WITH(ds_t(ss, ds_t::ROUND), ContainsSubstring("256 distinct values"));
  }

  SECTION("a range above 255 is rejected") {
    std::stringstream ss("a\n0\n256\n");
    REQUIRE_THROWS_WITH(ds_t(ss, ds_t::ROUND), ContainsSubstring("range (256)"));
  }

  SECTION("complete column with 255 distinct values loads") {
    std::stringstream ss(sequential_column_dataset(0, 254));
    ds_t ds(ss, ds_t::ROUND);
    REQUIRE(ds.num_instances() == 255);
    REQUIRE_THAT(ds.attribute_entropy(0), Catch::Matchers::WithinRel(std::log2(255.0), 1e-12));
  }

  SECTION("256 distinct values collide with the missing sentinel and are rejected") {
    std::stringstream ss(sequential_column_dataset(0, 255));
    REQUIRE_THROWS_WITH(ds_t(ss, ds_t::ROUND), ContainsSubstring("256 distinct values"));
  }

  SECTION("an observed raw value of 255 is data, not missing") {
    std::stringstream ss(sequential_column_dataset(200, 255));
    ds_t ds(ss, ds_t::ROUND);
    REQUIRE(ds.num_instances() == 56);
    REQUIRE_THAT(ds.attribute_entropy(0), Catch::Matchers::WithinRel(std::log2(56.0), 1e-12));
  }

  SECTION("imputation never sees an observed value as missing") {
    std::stringstream ss(sequential_column_dataset(0, 255));
    REQUIRE_THROWS_WITH(ds_t(ss, ds_t::ROUND, '\t', missing_strategy::IMPUTE_MODE),
                        ContainsSubstring("256 distinct values"));
  }

  SECTION("in-memory construction rejects 256 distinct values") {
    std::vector<int> data(256);
    std::iota(data.begin(), data.end(), 0);
    REQUIRE_THROWS_AS(ds_t(data, 256, 1), std::runtime_error);
  }

  SECTION("pairwise mode with 255 distinct values plus missing computes MI") {
    // 255 observed values occupy indices 0..254 and the sentinel occupies
    // 255, so the attribute has 256 histogram buckets.
    std::stringstream ss(sequential_column_dataset(0, 254, "?\t1\n"));
    ds_t ds(ss, ds_t::ROUND, '\t', missing_strategy::PAIRWISE);
    REQUIRE(ds.num_instances() == 256);
    REQUIRE_THAT(ds.mutual_information(0, 0), Catch::Matchers::WithinRel(std::log2(255.0), 1e-12));
    REQUIRE_THAT(ds.mutual_information(0, 1), Catch::Matchers::WithinRel(1.0, 1e-2));
  }
}

TEST_CASE("dataset rejects rows that disagree with the header", "[dataset]") {
  using ds_t = dataset<unsigned char>;

  SECTION("fewer data columns than header names") {
    std::stringstream ss("a\tb\tc\n1\t2\n3\t4\n");
    REQUIRE_THROWS_WITH(ds_t(ss), ContainsSubstring("header"));
  }

  SECTION("more data columns than header names") {
    std::stringstream ss("a\tb\n1\t2\t3\n4\t5\t6\n");
    REQUIRE_THROWS_WITH(ds_t(ss), ContainsSubstring("header"));
  }

  SECTION("final row ends in a delimiter at end of input") {
    std::stringstream ss("a\tb\n1\t2\n3\t");
    REQUIRE_THROWS_AS(ds_t(ss), std::runtime_error);
  }

  SECTION("a short row is not merged with the next one") {
    std::stringstream ss("a\tb\tc\n1\t\n2\t3\n");
    // Row 1 has two fields; it must fail on its own, not borrow from row 2.
    REQUIRE_THROWS_WITH(ds_t(ss, ds_t::ROUND, '\t', missing_strategy::PAIRWISE),
                        ContainsSubstring("2 column(s)"));
  }
}

TEST_CASE("dataset header is split like data rows", "[dataset]") {
  using ds_t = dataset<unsigned char>;

  SECTION("trailing delimiter on the header is an empty name") {
    std::stringstream ss("a\tb\t\n1\t2\t3\n");
    REQUIRE_THROWS_WITH(ds_t(ss), ContainsSubstring("empty attribute name"));
  }

  SECTION("adjacent delimiters in the header enclose an empty name") {
    std::stringstream ss("a\t\tb\n1\t2\t3\n");
    REQUIRE_THROWS_WITH(ds_t(ss), ContainsSubstring("empty attribute name"));
  }

  SECTION("trailing delimiter on header and rows") {
    std::stringstream ss("a\tb\t\n1\t2\t\n");
    REQUIRE_THROWS_WITH(ds_t(ss), ContainsSubstring("empty attribute name"));
  }

  SECTION("trailing delimiter on rows only is an extra field") {
    std::stringstream ss("a\tb\n1\t2\t\n");
    REQUIRE_THROWS_WITH(ds_t(ss), ContainsSubstring("header"));
  }

  SECTION("header-only input is rejected") {
    std::stringstream ss("a\tb\n");
    REQUIRE_THROWS_WITH(ds_t(ss), ContainsSubstring("no data rows"));
    std::stringstream no_newline("a\tb");
    REQUIRE_THROWS_WITH(ds_t(no_newline), ContainsSubstring("no data rows"));
  }

  SECTION("CRLF line endings load") {
    std::stringstream ss("a\tb\r\n1\t2\r\n3\t4\r\n");
    ds_t ds(ss);
    REQUIRE(ds.num_instances() == 2);
    REQUIRE(ds.attribute_name(1) == "b");
    REQUIRE(ds(1, 1) == 1);
  }

  SECTION("names keep their other characters") {
    std::stringstream ss("first name,second\n1,2\n3,4\n");
    ds_t ds(ss, ds_t::ROUND, ',');
    REQUIRE(ds.attribute_name(0) == "first name");
  }
}

TEST_CASE("an empty field is a missing value", "[dataset][missing]") {
  using ds_t = dataset<unsigned char>;

  SECTION("between delimiters") {
    std::stringstream ss("a\tb\tc\n1\t\t3\n4\t5\t6\n");
    ds_t ds(ss, ds_t::ROUND, '\t', missing_strategy::PAIRWISE);
    REQUIRE(ds.num_instances() == 2);
    REQUIRE(is_missing(ds(1, 0)));
    REQUIRE(!is_missing(ds(1, 1)));
  }

  SECTION("at the end of a row") {
    std::stringstream ss("a\tb\n1\t\n3\t4\n");
    ds_t ds(ss, ds_t::ROUND, '\t', missing_strategy::PAIRWISE);
    REQUIRE(ds.num_instances() == 2);
    REQUIRE(is_missing(ds(1, 0)));
  }

  SECTION("rejected under the error strategy") {
    std::stringstream ss("a\tb\tc\n1\t\t3\n");
    REQUIRE_THROWS_AS(ds_t(ss), std::runtime_error);
  }
}

TEST_CASE("matrix field parsing", "[matrix]") {
  matrix<double> m;

  SECTION("an empty field is an error when missing values are not allowed") {
    std::stringstream ss("1\t\t3\n");
    REQUIRE_THROWS_WITH(ss >> m, ContainsSubstring("empty field"));
  }

  SECTION("a newline after a trailing delimiter ends the row") {
    std::stringstream ss("1\t2\t3\n1\t\n2\t3\n");
    REQUIRE_THROWS_AS(ss >> m, std::runtime_error);
  }

  SECTION("one trailing carriage return per line is stripped") {
    std::stringstream ss("1\t2\r\n3\t4\r\n");
    ss >> m;
    REQUIRE(m.num_rows() == 2);
    REQUIRE(m(1, 1) == 4.0);
  }

  SECTION("blank lines between rows are skipped") {
    std::stringstream ss("1\t2\n\n3\t4\n\n");
    ss >> m;
    REQUIRE(m.num_rows() == 2);
    REQUIRE(m(1, 1) == 4.0);
  }

  SECTION("signs and exponents parse") {
    std::stringstream ss("+1\t-2.5e1\t.5\n");
    ss >> m;
    REQUIRE(m(0, 0) == 1.0);
    REQUIRE(m(0, 1) == -25.0);
    REQUIRE(m(0, 2) == 0.5);
  }

  SECTION("underflow is accepted as a tiny value and overflow is rejected") {
    std::stringstream dss("1e-400\t-1e-400\t5e-324\t1e-310\t+1e-400\n");
    dss >> m;
    REQUIRE(m(0, 0) == 0.0);
    REQUIRE(std::signbit(m(0, 1)));
    REQUIRE(m(0, 1) == 0.0);
    REQUIRE(m(0, 2) > 0.0);
    REQUIRE(m(0, 3) > 0.0);
    REQUIRE(m(0, 3) < std::numeric_limits<double>::min());
    REQUIRE(m(0, 4) == 0.0);

    matrix<float> f;
    std::stringstream fss("1e-50\t-1e-50\t1e-40\n");
    fss >> f;
    REQUIRE(f(0, 0) == 0.0F);
    REQUIRE(std::signbit(f(0, 1)));
    REQUIRE(f(0, 2) > 0.0F);
    REQUIRE(f(0, 2) < std::numeric_limits<float>::min());

    std::stringstream big("1\t1e400\n");
    REQUIRE_THROWS_WITH(big >> m, ContainsSubstring("'1e400'"));
    std::stringstream neg("-1e400\n");
    REQUIRE_THROWS_WITH(neg >> m, ContainsSubstring("'-1e400'"));
    std::stringstream fbig("1e39\n");
    REQUIRE_THROWS_WITH(fbig >> f, ContainsSubstring("'1e39'"));
    std::stringstream junk("1e-400x\n");
    REQUIRE_THROWS_WITH(junk >> m, ContainsSubstring("'1e-400x'"));
  }

  SECTION("infinity and trailing garbage are rejected") {
    std::stringstream inf_ss("1\tinf\n");
    REQUIRE_THROWS_WITH(inf_ss >> m, ContainsSubstring("'inf'"));
    std::stringstream junk_ss("1\t2x\n");
    REQUIRE_THROWS_WITH(junk_ss >> m, ContainsSubstring("'2x'"));
  }

  SECTION("missing tokens become NaN when allowed") {
    m.set_allow_missing(true);
    std::stringstream ss("NA\t?\tnan\tNaN\t\n");
    ss >> m;
    REQUIRE(m.num_columns() == 5);
    for (std::size_t c = 0; c < 5; ++c) {
      REQUIRE(std::isnan(m(0, c)));
    }
  }
}

TEST_CASE("matrix rejects a truncated final row", "[matrix]") {
  matrix<double> m;
  std::stringstream ss("1\t2\n3\t");
  REQUIRE_THROWS_WITH(ss >> m, ContainsSubstring("row 2"));
}

TEST_CASE("matrix rejects a non-numeric token when missing values are not allowed", "[matrix]") {
  matrix<double> m;
  std::stringstream ss("1\t2\nNA\t4\n5\t6\n");
  REQUIRE_THROWS_WITH(ss >> m, ContainsSubstring("'NA'"));
}

TEST_CASE("dataset in-memory constructor discretizes the source values", "[dataset]") {
  using ds_t = dataset<unsigned char>;
  std::vector<double> data = {2.6, 2.4, 3.0, 0.2};

  SECTION("ROUND") {
    ds_t ds(data, 4, 1, false, {}, ds_t::ROUND);
    // round -> 3 2 3 0 -> compacted 2 1 2 0
    REQUIRE(ds(0, 0) == 2);
    REQUIRE(ds(0, 1) == 1);
    REQUIRE(ds(0, 2) == 2);
    REQUIRE(ds(0, 3) == 0);
  }

  SECTION("FLOOR") {
    ds_t ds(data, 4, 1, false, {}, ds_t::FLOOR);
    // floor -> 2 2 3 0 -> compacted 1 1 2 0
    REQUIRE(ds(0, 0) == 1);
    REQUIRE(ds(0, 1) == 1);
    REQUIRE(ds(0, 2) == 2);
    REQUIRE(ds(0, 3) == 0);
  }

  SECTION("negative values") {
    std::vector<double> negative = {-3.0, -1.0, -3.0, 4.0};
    ds_t ds(negative, 4, 1);
    REQUIRE(ds(0, 0) == 0);
    REQUIRE(ds(0, 1) == 1);
    REQUIRE(ds(0, 2) == 0);
    REQUIRE(ds(0, 3) == 2);
  }

  SECTION("values beyond the storage type are rejected, not wrapped") {
    std::vector<double> wide = {0.0, 1000.0};
    REQUIRE_THROWS_AS(ds_t(wide, 2, 1), std::runtime_error);
  }

  SECTION("MI matches the stream constructor") {
    std::vector<int> ints = {0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1};
    ds_t from_vector(ints, 6, 3);
    std::stringstream ss(
        "class\tattr1\tattr2\n0\t0\t1\n0\t1\t1\n0\t0\t0\n1\t1\t1\n1\t0\t1\n1\t1\t1\n");
    ds_t from_stream(ss);
    REQUIRE(from_vector.mutual_information(0, 2) == from_stream.mutual_information(0, 2));
  }
}

TEST_CASE("dataset_view MI uses the view's own marginals", "[mrmre]") {
  // X has P(1) = 1/8 in the source. The view over instances {0,1,2,3,7,7,7,7}
  // has P(1) = 1/2, so MI(X; X) on the view must equal the view's H(X) = 1 bit.
  std::stringstream ss("x\ty\n0\t0\n0\t0\n0\t0\n0\t0\n0\t1\n0\t1\n0\t1\n1\t1\n");
  dataset<unsigned char> ds(ss);
  dataset_view<unsigned char> view(ds, {0, 1, 2, 3, 7, 7, 7, 7});

  REQUIRE_THAT(view.attribute_entropy(0), Catch::Matchers::WithinRel(1.0, 1e-12));
  REQUIRE_THAT(view.mutual_information(0, 0), Catch::Matchers::WithinRel(1.0, 1e-12));
  // MI never exceeds either marginal entropy
  REQUIRE(view.mutual_information(0, 1) <= view.attribute_entropy(0) + 1e-12);
  REQUIRE(view.mutual_information(0, 1) <= view.attribute_entropy(1) + 1e-12);

  SECTION("an identity view reproduces the source") {
    dataset_view<unsigned char> identity(ds, {0, 1, 2, 3, 4, 5, 6, 7});
    REQUIRE_THAT(identity.mutual_information(0, 1),
                 Catch::Matchers::WithinRel(ds.mutual_information(0, 1), 1e-12));
  }
}

TEST_CASE("dataset_view honors pairwise missing-value mode", "[mrmre][missing]") {
  using ds_t = dataset<unsigned char>;
  std::stringstream ss("c\ta\tb\n0\t0\t1\n1\t1\t?\n0\t0\t0\n1\t1\t1\n?\t0\t0\n1\t?\t1\n0\t0\t0\n");
  ds_t ds(ss, ds_t::ROUND, '\t', missing_strategy::PAIRWISE);

  SECTION("an identity view reproduces the source's pairwise MI") {
    dataset_view<unsigned char> identity(ds, {0, 1, 2, 3, 4, 5, 6});
    for (std::size_t i = 0; i < ds.num_attributes(); ++i) {
      for (std::size_t j = 0; j < ds.num_attributes(); ++j) {
        REQUIRE_THAT(identity.mutual_information(i, j),
                     Catch::Matchers::WithinAbs(ds.mutual_information(i, j), 1e-12));
      }
    }
  }

  SECTION("a weighted view skips missing pairs") {
    dataset_view<unsigned char> weighted(ds, {0, 1, 2, 3, 4, 5, 6}, {},
                                         {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0});
    REQUIRE_THAT(weighted.mutual_information(0, 2),
                 Catch::Matchers::WithinAbs(ds.mutual_information(0, 2), 1e-12));
  }

  SECTION("bootstrap ensemble runs") {
    auto result = mrmre(ds, 0, 2, 5, mrmre_method::BOOTSTRAP, 7);
    REQUIRE(result.solutions.size() == 5);
  }

  SECTION("stratified bootstrap keeps instances whose class is missing") {
    std::mt19937 gen(3);
    auto view = dataset_view<unsigned char>::stratified_bootstrap(ds, 0, gen);
    REQUIRE(view.num_instances() == ds.num_instances());
  }
}

#ifdef MRMR_HAS_CONTINUOUS

// ============================================================================
// Continuous dataset / KSG tests
// ============================================================================

TEST_CASE("continuous_dataset construction and basic properties", "[continuous]") {
  // 3 attributes, 100 instances
  std::vector<double> data(300);
  std::mt19937 gen(42);
  std::normal_distribution<double> dist(0.0, 1.0);
  for (auto &v : data) {
    v = dist(gen);
  }

  continuous_dataset<double> ds(data, 100, 3, {"x", "y", "z"});
  REQUIRE(ds.num_instances() == 100);
  REQUIRE(ds.num_attributes() == 3);
  REQUIRE(ds.attribute_name(0) == "x");
  REQUIRE(ds.attribute_entropy(0) > 0); // has variation
}

TEST_CASE("KSG MI on correlated Gaussian is approximately correct", "[continuous]") {
  // Generate bivariate Gaussian with known correlation rho=0.8
  // Analytical MI = -0.5 * log2(1 - rho^2) ≈ 0.737 bits
  double rho = 0.8;
  double true_mi_bits = -0.5 * std::log2(1.0 - rho * rho);

  std::size_t n = 5000;
  std::mt19937 gen(42);
  std::normal_distribution<double> norm(0.0, 1.0);

  // class attribute (binary for mRMR compatibility), x, y
  std::vector<double> data(n * 3);
  for (std::size_t i = 0; i < n; ++i) {
    double z1 = norm(gen);
    double z2 = norm(gen);
    double x = z1;
    double y = rho * z1 + std::sqrt(1.0 - rho * rho) * z2;
    data[i * 3 + 0] = (i % 2 == 0) ? 0.0 : 1.0; // class
    data[i * 3 + 1] = x;
    data[i * 3 + 2] = y;
  }

  continuous_dataset<double> ds(data, n, 3, {"class", "x", "y"}, 6);

  double mi = ds.mutual_information(1, 2);
  // With N=5000 and k=6, KSG Algorithm 1 gives <1% error on this distribution.
  // Use 20% tolerance to accommodate sampling variance across platforms/seeds.
  REQUIRE(mi > true_mi_bits * 0.8);
  REQUIRE(mi < true_mi_bits * 1.2);
}

TEST_CASE("mrmr works with continuous_dataset", "[continuous]") {
  std::size_t n = 200;
  std::mt19937 gen(42);
  std::normal_distribution<double> norm(0.0, 1.0);

  // class (0/1), feature correlated with class, random feature
  std::vector<double> data(n * 3);
  for (std::size_t i = 0; i < n; ++i) {
    double cls = (i < n / 2) ? 0.0 : 1.0;
    double corr_feat = cls + norm(gen) * 0.5; // correlated with class
    double rand_feat = norm(gen);             // uncorrelated
    data[i * 3 + 0] = cls;
    data[i * 3 + 1] = corr_feat;
    data[i * 3 + 2] = rand_feat;
  }

  continuous_dataset<double> ds(data, n, 3, {"class", "correlated", "random"}, 6);
  auto result = mrmr(ds, 0);

  auto &ranks = std::get<0>(result);
  auto &indices = std::get<1>(result);

  REQUIRE(ranks.size() == 3);
  REQUIRE(indices[0] == 0); // class at rank 0
  // Correlated feature should be ranked before random feature
  REQUIRE(indices[1] == 1);
}

TEST_CASE("mixed_dataset parses name:type header", "[mixed]") {
  std::string str("class:discrete\tfeature:continuous\tcat:discrete\n"
                  "0\t1.5\t2\n0\t2.3\t1\n1\t0.8\t3\n1\t3.1\t2\n");
  std::stringstream ss(str);
  mixed_dataset ds(ss);

  REQUIRE(ds.num_instances() == 4);
  REQUIRE(ds.num_attributes() == 3);
  REQUIRE(ds.attribute_name(0) == "class");
  REQUIRE(ds.attribute_name(1) == "feature");
  REQUIRE(ds.type_of(0) == column_type::DISCRETE);
  REQUIRE(ds.type_of(1) == column_type::CONTINUOUS);
  REQUIRE(ds.type_of(2) == column_type::DISCRETE);
}

TEST_CASE("mixed_dataset bare names default to discrete", "[mixed]") {
  std::string str("a\tb\tc:continuous\n0\t1\t1.5\n1\t0\t2.3\n");
  std::stringstream ss(str);
  mixed_dataset ds(ss);

  REQUIRE(ds.type_of(0) == column_type::DISCRETE);
  REQUIRE(ds.type_of(1) == column_type::DISCRETE);
  REQUIRE(ds.type_of(2) == column_type::CONTINUOUS);
}

TEST_CASE("mixed_dataset MI dispatch: DD, CC, DC pairs", "[mixed]") {
  // 4 attrs: class(D), discrete(D), continuous1(C), continuous2(C)
  std::string str("class:discrete\td:discrete\tc1:continuous\tc2:continuous\n"
                  "0\t0\t1.0\t2.0\n0\t1\t1.5\t2.5\n0\t0\t0.5\t1.5\n"
                  "1\t1\t3.0\t4.0\n1\t0\t3.5\t4.5\n1\t1\t2.5\t3.5\n");
  std::stringstream ss(str);
  mixed_dataset ds(ss);

  // DD pair
  double dd_mi = ds.mutual_information(0, 1);
  REQUIRE(dd_mi >= 0.0);

  // CC pair
  double cc_mi = ds.mutual_information(2, 3);
  REQUIRE(cc_mi >= 0.0);

  // DC pair (Ross estimator)
  double dc_mi = ds.mutual_information(0, 2);
  REQUIRE(dc_mi >= 0.0);
}

TEST_CASE("mrmr works with mixed_dataset", "[mixed]") {
  std::string str("class:discrete\td:discrete\tc:continuous\n"
                  "0\t0\t1.0\n0\t1\t1.5\n0\t0\t0.5\n"
                  "1\t1\t3.0\n1\t0\t3.5\n1\t1\t2.5\n");
  std::stringstream ss(str);
  mixed_dataset ds(ss);

  auto result = mrmr(ds, 0);
  auto &ranks = std::get<0>(result);
  REQUIRE(ranks.size() == 3);
  REQUIRE(ranks[0] == 0); // class at rank 0
}

TEST_CASE("mixed_dataset operator() and bootstrap resampling", "[mixed]") {
  std::string str("class:discrete\td:discrete\tc:continuous\n"
                  "0\t0\t1.0\n0\t1\t1.5\n0\t0\t0.5\n"
                  "1\t1\t3.0\n1\t0\t3.5\n1\t1\t2.5\n"
                  "0\t0\t1.2\n1\t1\t2.8\n"); // 8 instances for bootstrap
  std::stringstream ss(str);
  mixed_dataset ds(ss);

  // operator() returns double for both discrete and continuous
  REQUIRE(ds(0, 0) == 0.0); // class=0, discrete compacted value
  REQUIRE(ds(2, 0) == 1.0); // continuous column, first instance

  // Bootstrap resample produces a valid dataset
  std::mt19937 gen(42);
  auto sample = bootstrap_resample(ds, gen);
  REQUIRE(sample.num_instances() == ds.num_instances());
  REQUIRE(sample.num_attributes() == ds.num_attributes());
  for (std::size_t a = 0; a < sample.num_attributes(); ++a) {
    REQUIRE(sample.type_of(a) == ds.type_of(a));
  }

  // mrmr works on the bootstrap sample
  auto result = mrmr(sample, 0);
  REQUIRE(std::get<0>(result).size() == sample.num_attributes());
}

TEST_CASE("mrmre bootstrap works with mixed_dataset", "[mixed]") {
  std::string str("class:discrete\td:discrete\tc:continuous\n"
                  "0\t0\t1.0\n0\t1\t1.5\n0\t0\t0.5\n"
                  "1\t1\t3.0\n1\t0\t3.5\n1\t1\t2.5\n"
                  "0\t0\t1.2\n1\t1\t2.8\n");
  std::stringstream ss(str);
  mixed_dataset ds(ss);

  auto result = mrmre(ds, 0, 2, 2, mrmre_method::BOOTSTRAP, 42);
  REQUIRE(result.solutions.size() == 2);
  REQUIRE(result.consensus_ranking.size() == ds.num_attributes());
}

TEST_CASE("ksg_mi returns 0 for k=0 or insufficient data", "[continuous]") {
  double x[] = {1.0, 2.0, 3.0, 4.0, 5.0};
  double y[] = {2.0, 4.0, 6.0, 8.0, 10.0};

  // k=0 should return 0 (degenerate, not crash)
  REQUIRE(ksg_mi(x, y, 5, 0) == 0.0);

  // n <= k+1 should return 0
  REQUIRE(ksg_mi(x, y, 2, 6) == 0.0);
  REQUIRE(ksg_mi(x, y, 7, 6) == 0.0);

  // n = k+2 = 8 is the minimum that computes (not tested here for exact value)
}

TEST_CASE("ross_mixed_mi returns 0 for k=0", "[continuous]") {
  unsigned char disc[] = {0, 0, 1, 1, 0, 1, 0, 1, 0, 1};
  double cont[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0};

  REQUIRE(ross_mixed_mi(disc, cont, 10, 0) == 0.0);
}

TEST_CASE("continuous_dataset with zero instances does not crash", "[continuous]") {
  std::vector<double> empty_data;
  continuous_dataset<double> ds(empty_data, 0, 3, {"a", "b", "c"});

  REQUIRE(ds.num_instances() == 0);
  REQUIRE(ds.num_attributes() == 3);
  REQUIRE(ds.attribute_entropy(0) == 0.0); // no variation
}

TEST_CASE("continuous_dataset<float> produces valid MI", "[continuous]") {
  // Same correlated Gaussian as the double test, but stored as float
  double rho = 0.8;
  double true_mi_bits = -0.5 * std::log2(1.0 - rho * rho);

  std::size_t n = 2000;
  std::mt19937 gen(42);
  std::normal_distribution<float> norm(0.0f, 1.0f);

  std::vector<float> data(n * 3);
  for (std::size_t i = 0; i < n; ++i) {
    float z1 = norm(gen);
    float z2 = norm(gen);
    data[i * 3 + 0] = (i % 2 == 0) ? 0.0f : 1.0f;
    data[i * 3 + 1] = z1;
    auto rho_f = static_cast<float>(rho);
    data[i * 3 + 2] = rho_f * z1 + std::sqrt(1.0f - rho_f * rho_f) * z2;
  }

  continuous_dataset<float> ds(data, n, 3, {"class", "x", "y"}, 6);

  double mi = ds.mutual_information(1, 2);
  // Float precision reduces accuracy; use wider tolerance than double test
  REQUIRE(mi > true_mi_bits * 0.5);
  REQUIRE(mi < true_mi_bits * 1.5);
}

TEST_CASE("KSG sort cache returns consistent results across repeated calls", "[continuous]") {
  // Verify that MI values are identical whether the sort cache hits or misses.
  // The first call is always a cache miss; the second call for the same column
  // should hit the cache and return the identical value.
  std::size_t n = 500;
  std::mt19937 gen(42);
  std::normal_distribution<double> norm(0.0, 1.0);

  std::vector<double> data(n * 4);
  for (std::size_t i = 0; i < n; ++i) {
    data[i * 4 + 0] = (i % 2 == 0) ? 0.0 : 1.0;
    data[i * 4 + 1] = norm(gen);
    data[i * 4 + 2] = norm(gen);
    data[i * 4 + 3] = norm(gen);
  }

  continuous_dataset<double> ds(data, n, 4, {"class", "a", "b", "c"}, 6);

  // MI(a, b) — cold cache
  double mi_ab_1 = ds.mutual_information(1, 2);
  // MI(a, c) — a should hit cache (same first arg)
  double mi_ac = ds.mutual_information(1, 3);
  // MI(a, b) again — should match first call exactly
  double mi_ab_2 = ds.mutual_information(1, 2);

  REQUIRE(mi_ab_1 == mi_ab_2);
  (void)mi_ac; // used to exercise cache, value not checked
}

TEST_CASE("ksg_mi and ross_mixed_mi see new contents of a reused buffer", "[continuous]") {
  std::size_t const n = 2000;
  std::mt19937 gen(1);
  std::normal_distribution<double> norm(0.0, 1.0);
  double const rho = 0.9;
  std::vector<double> x(n), y(n), z(n);
  std::vector<unsigned char> label(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = norm(gen);
    y[i] = rho * x[i] + std::sqrt(1 - rho * rho) * norm(gen);
    z[i] = 5.0 * norm(gen) + 100.0;
    label[i] = x[i] > 0 ? 1 : 0;
  }

  SECTION("ksg_mi") {
    std::vector<double> buffer = z;
    (void)ksg_mi(buffer.data(), y.data(), n, 6);
    buffer = x; // same allocation, new contents
    std::vector<double> const fresh = x;
    double const reused = ksg_mi(buffer.data(), y.data(), n, 6);
    double const expected = ksg_mi(fresh.data(), y.data(), n, 6);
    REQUIRE(reused == expected);
  }

  SECTION("ross_mixed_mi") {
    std::vector<double> buffer = z;
    (void)ross_mixed_mi(label.data(), buffer.data(), n, 6);
    buffer = x;
    std::vector<double> const fresh = x;
    double const reused = ross_mixed_mi(label.data(), buffer.data(), n, 6);
    double const expected = ross_mixed_mi(label.data(), fresh.data(), n, 6);
    REQUIRE(reused == expected);
  }
}

TEST_CASE("KSG sort cache is keyed on a hash of the column's contents", "[continuous]") {
  std::vector<double> column(1000);
  for (std::size_t i = 0; i < column.size(); ++i) {
    column[i] = std::sin(static_cast<double>(i)) * 100.0;
  }
  detail::sorted_marginal_cache cache;
  double const *sorted = cache.get_or_sort(column.data(), column.size(), nullptr);
  REQUIRE(cache.misses == 1);
  REQUIRE(std::is_sorted(sorted, sorted + column.size()));

  SECTION("identical contents in another buffer hit") {
    std::vector<double> const copy = column;
    (void)cache.get_or_sort(copy.data(), copy.size(), nullptr);
    REQUIRE(cache.misses == 1);
  }

  SECTION("refilling the same buffer with different contents misses") {
    for (auto &v : column) {
      v = -v;
    }
    sorted = cache.get_or_sort(column.data(), column.size(), nullptr);
    REQUIRE(cache.misses == 2);
    REQUIRE(sorted[0] == *std::min_element(column.begin(), column.end()));
  }

  SECTION("a single-ULP change misses") {
    column[500] = std::nextafter(column[500], std::numeric_limits<double>::infinity());
    (void)cache.get_or_sort(column.data(), column.size(), nullptr);
    REQUIRE(cache.misses == 2);
  }

  SECTION("a different length misses") {
    (void)cache.get_or_sort(column.data(), column.size() - 1, nullptr);
    REQUIRE(cache.misses == 2);
  }

  SECTION("signed zero and NaN payloads are distinct bit patterns") {
    std::vector<double> zeros(8, 0.0);
    (void)cache.get_or_sort(zeros.data(), zeros.size(), nullptr);
    zeros[3] = -0.0;
    (void)cache.get_or_sort(zeros.data(), zeros.size(), nullptr);
    REQUIRE(cache.misses == 3);
  }

  SECTION("the entry stores no copy of the column") {
    // Only the sorted values are held: one vector, the key and two scalars.
    STATIC_REQUIRE(sizeof(detail::sorted_marginal_cache) <= sizeof(detail::column_key) +
                                                                sizeof(std::vector<double>) +
                                                                2 * sizeof(std::size_t));
    REQUIRE(cache.sorted.size() == column.size());
  }
}

TEST_CASE("continuous_dataset rejects malformed rows", "[continuous]") {
  SECTION("non-numeric token") {
    std::stringstream ss("a\tb\n1\t2\n3\t4\nNA\t5\n6\t7\n8\t9\n");
    REQUIRE_THROWS_WITH(continuous_dataset<double>(ss), ContainsSubstring("'NA'"));
  }

  SECTION("ragged rows") {
    std::stringstream ss("a\tb\n1\t2\n3\n4\t5\n6\n");
    REQUIRE_THROWS_AS(continuous_dataset<double>(ss), std::runtime_error);
  }

  SECTION("row width differs from header") {
    std::stringstream ss("a\tb\tc\n1\t2\n3\t4\n");
    REQUIRE_THROWS_WITH(continuous_dataset<double>(ss), ContainsSubstring("header"));
  }

  SECTION("well-formed input still parses") {
    std::stringstream ss("a\tb\n1\t2\n3\t4.5\n");
    continuous_dataset<double> ds(ss);
    REQUIRE(ds.num_instances() == 2);
    REQUIRE(ds(1, 1) == 4.5);
  }
}

TEST_CASE("continuous and mixed headers are split like data rows", "[continuous][mixed]") {
  SECTION("empty names") {
    for (char const *text : {"a\tb\t\n1\t2\t3\n", "a\t\tb\n1\t2\t3\n", "a\tb\t\n1\t2\t\n"}) {
      std::stringstream c(text);
      REQUIRE_THROWS_WITH(continuous_dataset<double>(c), ContainsSubstring("empty attribute name"));
      std::stringstream m(text);
      REQUIRE_THROWS_WITH(mixed_dataset(m), ContainsSubstring("empty attribute name"));
    }
  }

  SECTION("trailing delimiter on rows only") {
    std::stringstream c("a\tb\n1\t2\t\n");
    REQUIRE_THROWS_WITH(continuous_dataset<double>(c), ContainsSubstring("header"));
    std::stringstream m("a\tb\n1\t2\t\n");
    REQUIRE_THROWS_WITH(mixed_dataset(m), ContainsSubstring("header"));
  }

  SECTION("header-only input is rejected") {
    std::stringstream c("a\tb\n");
    REQUIRE_THROWS_WITH(continuous_dataset<double>(c), ContainsSubstring("no data rows"));
    std::stringstream m("a:continuous\tb\n");
    REQUIRE_THROWS_WITH(mixed_dataset(m), ContainsSubstring("no data rows"));
  }

  SECTION("CRLF line endings load, including type annotations") {
    std::stringstream c("a\tb\r\n1\t2\r\n3\t4.5\r\n");
    continuous_dataset<double> cds(c);
    REQUIRE(cds.num_instances() == 2);
    REQUIRE(cds.attribute_name(1) == "b");
    REQUIRE(cds(1, 1) == 4.5);

    std::stringstream m("a:continuous\tb:discrete\r\n1.5\t2\r\n3\t4\r\n");
    mixed_dataset mds(m);
    REQUIRE(mds.num_instances() == 2);
    REQUIRE(mds.type_of(0) == column_type::CONTINUOUS);
    REQUIRE(mds.type_of(1) == column_type::DISCRETE);
    REQUIRE(mds.attribute_name(1) == "b");
  }
}

TEST_CASE("mixed_dataset rejects malformed rows", "[mixed]") {
  SECTION("non-numeric token") {
    std::stringstream ss("a:continuous\tb:continuous\n1\t2\n3\t4\nNA\t5\n6\t7\n8\t9\n");
    REQUIRE_THROWS_WITH(mixed_dataset(ss), ContainsSubstring("'NA'"));
  }

  SECTION("ragged rows") {
    std::stringstream ss("a\tb:continuous\n1\t2\n3\n4\t5\n6\n");
    REQUIRE_THROWS_AS(mixed_dataset(ss), std::runtime_error);
  }

  SECTION("row width differs from header") {
    std::stringstream ss("a\tb\tc\n1\t2\n3\t4\n");
    REQUIRE_THROWS_WITH(mixed_dataset(ss), ContainsSubstring("header"));
  }
}

TEST_CASE("mixed_dataset discrete columns hold up to 256 distinct values", "[mixed]") {
  std::vector<double> data;
  for (int i = 0; i < 256; ++i) {
    data.push_back(i);
    data.push_back(i % 3);
  }
  mixed_dataset ds({column_type::DISCRETE, column_type::DISCRETE}, data, 256, 2, {}, 6);
  REQUIRE_THAT(ds.attribute_entropy(0), Catch::Matchers::WithinRel(8.0, 1e-12));
  REQUIRE_THAT(ds.mutual_information(0, 0), Catch::Matchers::WithinRel(8.0, 1e-12));

  data.push_back(256); // range 256
  data.push_back(0);
  REQUIRE_THROWS_WITH(
      mixed_dataset({column_type::DISCRETE, column_type::DISCRETE}, data, 257, 2, {}, 6),
      ContainsSubstring("range"));
}

TEST_CASE("mixed_dataset bootstrap sample has consistent value codes", "[mixed]") {
  // Ten distinct values, one instance each: a resample almost surely misses
  // some, so MI must not size its histogram from the sample's value count.
  std::vector<double> data;
  for (int i = 0; i < 10; ++i) {
    data.push_back(i);
    data.push_back(i % 2);
    data.push_back(0.37 * i + (i % 3));
  }
  mixed_dataset ds({column_type::DISCRETE, column_type::DISCRETE, column_type::CONTINUOUS}, data,
                   10, 3, {}, 2);
  for (unsigned seed = 0; seed < 20; ++seed) {
    std::mt19937 gen(seed);
    auto sample = bootstrap_resample(ds, gen);
    for (std::size_t a = 0; a < 3; ++a) {
      for (std::size_t b = 0; b < 3; ++b) {
        (void)sample.mutual_information(a, b);
      }
    }
    REQUIRE_THAT(sample.mutual_information(0, 0),
                 Catch::Matchers::WithinRel(sample.attribute_entropy(0), 1e-12));
  }
}

TEST_CASE("mixed_dataset bootstrap sample keeps the source's value codes", "[mixed]") {
  // Column 2 is continuous with a distinct value per row, so it identifies the
  // source row each sample row was drawn from.
  std::vector<double> data;
  for (int i = 0; i < 12; ++i) {
    data.push_back(10 + 3 * i);    // discrete: 12 values, codes 0..11
    data.push_back(i % 4);         // discrete: codes 0..3
    data.push_back(0.5 + 1.0 * i); // continuous row id
  }
  mixed_dataset ds({column_type::DISCRETE, column_type::DISCRETE, column_type::CONTINUOUS}, data,
                   12, 3, {}, 2);
  for (unsigned seed = 0; seed < 10; ++seed) {
    std::mt19937 gen(seed);
    auto sample = bootstrap_resample(ds, gen);
    for (std::size_t i = 0; i < sample.num_instances(); ++i) {
      auto const row = static_cast<std::size_t>(sample(2, i) - 0.5);
      REQUIRE(sample(2, i) == ds(2, row));
      REQUIRE(sample(0, i) == ds(0, row));
      REQUIRE(sample(1, i) == ds(1, row));
    }
  }
}

#endif // MRMR_HAS_CONTINUOUS

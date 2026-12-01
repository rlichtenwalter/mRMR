// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2018-2026 Ryan N. Lichtenwalter

#ifndef MRMR_CONTINUOUS_DATASET_HPP
#define MRMR_CONTINUOUS_DATASET_HPP

#ifdef MRMR_HAS_CONTINUOUS

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <limits>
#include <locale>
#include <mrmr/detail/delimiter_ctype.hpp>
#include <mrmr/ksg_estimator.hpp>
#include <mrmr/matrix.hpp>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

/**
 * @brief Dataset container for continuous (real-valued) data with KSG-based MI.
 *
 * Stores raw floating-point values without discretization. Mutual information
 * is computed using the KSG Algorithm 1 (Kraskov et al., 2004) with Chebyshev
 * distance, providing consistent MI estimates without discretization bias.
 *
 * Satisfies the DataSource concept: num_instances(), num_attributes(),
 * attribute_name(), attribute_entropy(), mutual_information().
 *
 * @tparam FloatT Floating-point storage type (typically double; float halves
 *                cache pressure at the cost of precision for distance computation).
 */
template <typename FloatT = double> class continuous_dataset {
  static_assert(std::is_floating_point<FloatT>::value,
                "continuous_dataset requires a floating-point storage type");

public:
  using value_type = FloatT;

  /** @brief Construct an empty dataset. */
  continuous_dataset() : _num_instances(0) {}

  /**
   * @brief Construct from a delimited text stream.
   *
   * Every row must have exactly as many numeric fields as the header has
   * names. Missing values are not supported.
   *
   * @param is        Input stream with header + data rows.
   * @param delimiter Field separator (default tab).
   * @param ksg_k     Number of neighbors for KSG MI estimation (default 6).
   * @throws std::runtime_error If the header newline is missing, a field is not
   *                            a number, or a row's field count differs from
   *                            the header's.
   */
  continuous_dataset(std::istream &is, char delimiter = '\t', std::size_t ksg_k = 6);

  /**
   * @brief Construct from an in-memory data vector.
   *
   * @param data           Flat row-major data vector.
   * @param num_instances  Number of instances (rows).
   * @param num_attributes Number of attributes (columns).
   * @param names          Attribute names.
   * @param ksg_k          KSG neighbor count.
   */
  continuous_dataset(std::vector<FloatT> data, std::size_t num_instances,
                     std::size_t num_attributes, std::vector<std::string> names = {},
                     std::size_t ksg_k = 6);

  std::size_t num_instances() const { return _num_instances; }
  std::size_t num_attributes() const { return _names.size(); }
  std::string attribute_name(std::size_t attr) const { return _names[attr]; }
  std::size_t ksg_k() const { return _ksg_k; }

  /**
   * @brief Return whether this attribute has variation (non-constant).
   *
   * For continuous data, differential entropy can be negative, so the
   * discrete convention of "entropy > 0 means useful" does not apply.
   * This method checks whether the attribute has at least 2 distinct values.
   * mrmr() uses this via attribute_entropy() > 0 to filter useful attributes.
   * We return 1.0 for varying attributes and 0.0 for constant, preserving
   * the mrmr() filter semantics.
   */
  double attribute_entropy(std::size_t attr) const { return _has_variation[attr] ? 1.0 : 0.0; }

  /**
   * @brief Compute MI between two continuous attributes using KSG Algorithm 1.
   */
  double mutual_information(std::size_t attr1, std::size_t attr2) const;

  /** @brief Access a single cell value. */
  FloatT operator()(std::size_t attr, std::size_t inst) const {
    return _data[attr * _num_instances + inst];
  }

private:
  void compute_variation();

  // Tag-dispatch helpers for mutual_information: FloatT==double passes column
  // pointers directly (zero-copy); other FloatT converts via thread_local scratch.
  // Both rely on ksg_mi's content-keyed sort cache for outer-loop reuse.
  double mutual_information_ksg(std::size_t attr1, std::size_t attr2,
                                std::true_type /*is_double*/) const;
  double mutual_information_ksg(std::size_t attr1, std::size_t attr2,
                                std::false_type /*not_double*/) const;

  std::vector<std::string> _names;
  std::vector<FloatT> _data; // column-major: attr * num_instances + inst
  std::size_t _num_instances;
  std::vector<bool> _has_variation;
  std::size_t _ksg_k;
};

// ============================================================================
// Implementation
// ============================================================================

template <typename FloatT>
continuous_dataset<FloatT>::continuous_dataset(std::istream &is, char delimiter, std::size_t ksg_k)
    : _ksg_k(ksg_k) {
  is.imbue(std::locale(is.getloc(), new delimiter_ctype(delimiter)));

  // Read header
  std::string name;
  while (is.good() && is.peek() != '\n') {
    is >> name;
    _names.push_back(name);
  }
  if (is.peek() != '\n') {
    throw std::runtime_error("missing required newline after header");
  }

  // Read data row by row (matrix validates every row's field count and rejects
  // non-numeric tokens), then transpose to column-major
  matrix<FloatT> rows;
  rows.set_delimiter(delimiter);
  is >> rows;
  std::size_t n_attr = _names.size();
  if (rows.num_rows() > 0 && rows.num_columns() != n_attr) {
    throw std::runtime_error("data rows have " + std::to_string(rows.num_columns()) +
                             " column(s) but the header names " + std::to_string(n_attr));
  }
  _num_instances = rows.num_rows();

  _data.resize(n_attr * _num_instances);
  for (std::size_t inst = 0; inst < _num_instances; ++inst) {
    for (std::size_t attr = 0; attr < n_attr; ++attr) {
      _data[attr * _num_instances + inst] = rows(inst, attr);
    }
  }

  compute_variation();
}

template <typename FloatT>
continuous_dataset<FloatT>::continuous_dataset(std::vector<FloatT> data, std::size_t num_instances,
                                               std::size_t num_attributes,
                                               std::vector<std::string> names, std::size_t ksg_k)
    : _names(std::move(names)), _num_instances(num_instances), _ksg_k(ksg_k) {
  if (num_instances * num_attributes != data.size()) {
    throw std::logic_error("data size must equal num_instances * num_attributes");
  }
  if (_names.empty()) {
    for (std::size_t i = 0; i < num_attributes; ++i) {
      _names.emplace_back("attr" + std::to_string(i));
    }
  }

  // Transpose from row-major to column-major
  _data.resize(num_attributes * num_instances);
  for (std::size_t inst = 0; inst < num_instances; ++inst) {
    for (std::size_t attr = 0; attr < num_attributes; ++attr) {
      _data[attr * num_instances + inst] = data[inst * num_attributes + attr];
    }
  }

  compute_variation();
}

template <typename FloatT> void continuous_dataset<FloatT>::compute_variation() {
  _has_variation.resize(num_attributes(), false);
  if (_num_instances == 0) {
    return;
  }
  for (std::size_t attr = 0; attr < num_attributes(); ++attr) {
    FloatT first = _data[attr * _num_instances];
    for (std::size_t inst = 1; inst < _num_instances; ++inst) {
      if (_data[attr * _num_instances + inst] != first) {
        _has_variation[attr] = true;
        break;
      }
    }
  }
}

template <typename FloatT>
double continuous_dataset<FloatT>::mutual_information(std::size_t attr1, std::size_t attr2) const {
  if (!_has_variation[attr1] || !_has_variation[attr2]) {
    return 0.0;
  }

  return mutual_information_ksg(attr1, attr2, std::is_same<FloatT, double>{});
}

// Tag-dispatch overload: FloatT is double — pass column pointers directly.
// ksg_mi's internal single-entry sort cache recognizes a repeated column by
// its contents and reuses the sort across MI calls.
template <typename FloatT>
double continuous_dataset<FloatT>::mutual_information_ksg(std::size_t attr1, std::size_t attr2,
                                                          std::true_type /*is_double*/) const {
  return ksg_mi(&_data[attr1 * _num_instances], &_data[attr2 * _num_instances], _num_instances,
                _ksg_k);
}

// Tag-dispatch overload: FloatT is not double — convert into thread_local
// double scratch buffers (intentionally leaked, as in ksg_estimator.hpp).
//
// The scratch buffers are refilled on every call, which is safe because
// ksg_mi's sort cache is keyed on contents, not on the buffer address: when
// attr1 is fixed across inner-loop iterations its converted column is
// unchanged and the sort is still reused. The O(N) conversion is negligible
// next to the kd-tree build and search.
template <typename FloatT>
double continuous_dataset<FloatT>::mutual_information_ksg(std::size_t attr1, std::size_t attr2,
                                                          std::false_type /*not_double*/) const {
  static thread_local auto *x_ptr = new std::vector<double>();
  static thread_local auto *y_ptr = new std::vector<double>();

  auto convert = [this](std::vector<double> &out, std::size_t attr) {
    auto const first = _data.cbegin() + static_cast<std::ptrdiff_t>(attr * _num_instances);
    out.assign(first, first + static_cast<std::ptrdiff_t>(_num_instances));
  };

  convert(*x_ptr, attr1);
  convert(*y_ptr, attr2);
  return ksg_mi(x_ptr->data(), y_ptr->data(), _num_instances, _ksg_k);
}

#endif // MRMR_HAS_CONTINUOUS

#endif // MRMR_CONTINUOUS_DATASET_HPP

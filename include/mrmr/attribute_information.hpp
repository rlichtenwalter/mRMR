// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2018-2026 Ryan N. Lichtenwalter

#ifndef MRMR_ATTRIBUTE_INFORMATION_HPP
#define MRMR_ATTRIBUTE_INFORMATION_HPP

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <mrmr/typedef.hpp>
#include <numbers>
#include <valarray>

/**
 * @brief Computes and caches information-theoretic measures for a single attribute.
 *
 * Accepts a range of discretized values and precomputes the marginal probability
 * distribution and Shannon entropy for efficient repeated lookup. Input values
 * must be contiguous integers in [0, num_values), as produced by
 * dataset::transpose_and_discretize. Missing values are not supported; the caller
 * must ensure complete data before construction.
 *
 * @tparam T Unsigned integer type for attribute values. Must have
 *           std::numeric_limits<T>::max() <= 255 (typically unsigned char).
 */
template <typename T> class attribute_information {
  static_assert(std::numeric_limits<T>::max() <= 255,
                "attribute_information only supports types with max value <= 255");

public:
  /**
   * @brief Construct from a range of discretized attribute values.
   *
   * Computes the marginal probability distribution and Shannon entropy over
   * all values in [first, last). The range must be non-empty and values must
   * be contiguous integers in [0, k) for some k <= std::numeric_limits<T>::max().
   *
   * @tparam ForwardIterator Iterator type satisfying ForwardIterator requirements.
   * @param first Iterator to the first element of the attribute value range.
   * @param last  Iterator one past the last element of the attribute value range.
   */
  template <typename ForwardIterator>
  attribute_information(ForwardIterator first, ForwardIterator last);

  /**
   * @brief Return the number of distinct values observed for this attribute.
   *
   * Returned as std::size_t rather than T: a T of width 8 bits can hold 256
   * distinct values (255 observed values plus the missing sentinel in pairwise
   * mode), and 256 does not fit in T.
   */
  std::size_t num_values() const;

  /** @brief Return the Shannon entropy of this attribute in bits. */
  double entropy() const;

  /**
   * @brief Return the marginal probability of a given value index.
   *
   * @param index Dense value index in [0, num_values()).
   * @return Marginal probability P(X = index).
   */
  probability marginal_probability(T index) const;

private:
  double _entropy;
  std::valarray<probability> _pdf;
};

template <typename T>
template <typename ForwardIterator>
attribute_information<T>::attribute_information(ForwardIterator first, ForwardIterator last) {
  // determine number of elements (std::distance is correct for all iterator categories)
  auto count = static_cast<std::size_t>(std::distance(first, last));

  // compute temporary histogram on fast integral type
  std::array<unsigned int, std::numeric_limits<T>::max() + 1> temp_histogram = {};
  while (first != last) {
    ++temp_histogram[*first];
    ++first;
  }

  // find non-zero values in histogram and populate storage-optimized final PDF
  // Counted in std::size_t: up to numeric_limits<T>::max() + 1 buckets can be
  // populated, which overflows T itself.
  auto const buckets =
      static_cast<std::size_t>(std::count_if(std::cbegin(temp_histogram), std::cend(temp_histogram),
                                             [](unsigned int freq) { return freq != 0; }));
  _pdf.resize(buckets);
  std::copy_if(std::cbegin(temp_histogram), std::cend(temp_histogram), std::begin(_pdf),
               [](unsigned int freq) { return freq != 0; });
  _pdf = _pdf / static_cast<double>(count);

  // compute entropy (natural-log result divided by ln(2) yields log2)
  _entropy = -1 * (_pdf * std::log(_pdf)).sum() / std::numbers::ln2;
}

template <typename T> std::size_t attribute_information<T>::num_values() const {
  return _pdf.size();
}

template <typename T> double attribute_information<T>::entropy() const { return _entropy; }

template <typename T> probability attribute_information<T>::marginal_probability(T index) const {
  assert(index < num_values());
  return _pdf[index];
}

#endif

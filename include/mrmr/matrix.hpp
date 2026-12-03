// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2018-2026 Ryan N. Lichtenwalter

#ifndef MRMR_MATRIX_HPP
#define MRMR_MATRIX_HPP

#include <algorithm>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <valarray>
#include <vector>

namespace detail {

/** @brief Drop one trailing carriage return, so CRLF line endings load. */
inline std::string_view strip_cr(std::string_view line) {
  if (!line.empty() && line.back() == '\r') {
    line.remove_suffix(1);
  }
  return line;
}

/**
 * @brief Split one line into fields.
 *
 * Every delimiter separates two fields, whichever character it is (space
 * included), so repeated delimiters, or a delimiter at the start or end of the
 * line, enclose empty fields. Runs of delimiters are never collapsed. The views
 * in @p fields refer into @p line.
 */
inline void split_fields(std::string_view line, char delimiter,
                         std::vector<std::string_view> &fields) {
  fields.clear();
  std::size_t start = 0;
  while (true) {
    auto const end = line.find(delimiter, start);
    if (end == std::string_view::npos) {
      fields.push_back(line.substr(start));
      return;
    }
    fields.push_back(line.substr(start, end - start));
    start = end + 1;
  }
}

/**
 * @brief Read and split the header line of a delimited file.
 *
 * The header is split exactly like a data row (split_fields), after dropping
 * one trailing carriage return.
 *
 * @throws std::runtime_error If there is no header line or a name is empty.
 */
inline std::vector<std::string> read_header(std::istream &is, char delimiter) {
  std::string line;
  if (!std::getline(is, line)) {
    throw std::runtime_error("missing header line");
  }
  std::vector<std::string_view> fields;
  split_fields(strip_cr(line), delimiter, fields);
  std::vector<std::string> names;
  names.reserve(fields.size());
  for (std::size_t i = 0; i < fields.size(); ++i) {
    if (fields[i].empty()) {
      throw std::runtime_error("empty attribute name in header column " + std::to_string(i + 1));
    }
    names.emplace_back(fields[i]);
  }
  return names;
}

/**
 * @brief Parse delimited data rows, appending values row-major to @p out.
 *
 * One line is one row: fields are split by split_fields after dropping one
 * trailing carriage return, a newline always ends the row, and lines with no
 * characters are skipped. Missing-value tokens (NA, NaN, nan, ?, empty field)
 * become quiet NaN when @p allow_missing is set for floating-point T; any
 * other token that is not a complete, finite number throws.
 *
 * @param expected_columns Required field count per row (the header's), or 0 to
 *                         take it from the first row.
 * @return {rows, columns}.
 * @throws std::runtime_error On a bad token or a row with the wrong field count.
 */
template <typename T>
std::pair<std::size_t, std::size_t> read_rows(std::istream &is, char delimiter, bool allow_missing,
                                              std::size_t expected_columns, std::vector<T> &out) {
  std::size_t rows = 0;
  std::size_t columns = expected_columns;

  auto parse_field = [&](std::string_view field, std::size_t column) -> T {
    bool const missing_token =
        field.empty() || field == "NA" || field == "NaN" || field == "nan" || field == "?";
    if (missing_token && allow_missing && std::is_floating_point<T>::value) {
      return std::numeric_limits<T>::quiet_NaN();
    }
    if (field.empty()) {
      throw std::runtime_error("empty field at row " + std::to_string(rows) + ", column " +
                               std::to_string(column + 1));
    }
    // std::from_chars does not accept a leading '+'; operator>> did.
    std::string_view digits = field;
    if (digits.size() > 1 && digits.front() == '+' && digits[1] != '+' && digits[1] != '-') {
      digits.remove_prefix(1);
    }
    T value{};
    auto const [end, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), value);
    bool valid = ec == std::errc() && end == digits.data() + digits.size();
    if constexpr (std::is_floating_point<T>::value) {
      if (ec == std::errc::result_out_of_range) {
        // from_chars reports underflow like overflow and leaves value unset.
        // Re-parse: underflow rounds to zero or a subnormal, overflow is +-HUGE_VAL.
        std::string const text(digits);
        char *text_end = nullptr;
        if constexpr (std::is_same<T, float>::value) {
          value = std::strtof(text.c_str(), &text_end);
        } else if constexpr (std::is_same<T, double>::value) {
          value = std::strtod(text.c_str(), &text_end);
        } else {
          value = std::strtold(text.c_str(), &text_end);
        }
        valid = text_end == text.c_str() + text.size();
      }
      valid = valid && std::isfinite(value);
    }
    if (!valid) {
      throw std::runtime_error("invalid value '" + std::string(field) + "' at row " +
                               std::to_string(rows) + ", column " + std::to_string(column + 1));
    }
    return value;
  };

  std::string line;
  std::vector<std::string_view> fields;
  while (std::getline(is, line)) {
    auto const content = strip_cr(line);
    if (content.empty()) {
      continue;
    }
    ++rows;
    split_fields(content, delimiter, fields);
    if (columns == 0) {
      columns = fields.size();
    } else if (fields.size() != columns) {
      if (expected_columns != 0) {
        throw std::runtime_error("row " + std::to_string(rows) + " has " +
                                 std::to_string(fields.size()) +
                                 " column(s) but the header names " + std::to_string(columns));
      }
      throw std::runtime_error("inconsistent number of columns at matrix row " +
                               std::to_string(rows) + " (" + std::to_string(fields.size()) +
                               " instead of " + std::to_string(columns) + ")");
    }
    for (std::size_t c = 0; c < fields.size(); ++c) {
      out.push_back(parse_field(fields[c], c));
    }
  }
  return {rows, rows == 0 ? 0 : columns};
}

} // namespace detail

/**
 * @brief A dense, row-major two-dimensional matrix backed by std::valarray.
 *
 * Provides O(1) element access and an efficient slice-based transpose. The
 * delimiter character controls how rows and columns are separated when reading
 * from or writing to streams.
 *
 * @tparam T Element type stored in the matrix.
 */
template <typename T> class matrix {
  template <typename U> friend bool operator==(matrix<U> const &lhs, matrix<U> const &rhs);

public:
  /** @brief Alias for the element type. */
  using value_type = T;

  /** @brief Construct a 0x0 matrix. */
  matrix();

  /**
   * @brief Construct a value-initialized matrix of the given dimensions.
   *
   * @param num_rows    Number of rows.
   * @param num_columns Number of columns.
   */
  matrix(std::size_t num_rows, std::size_t num_columns);

  /**
   * @brief Construct a matrix filled with a constant value.
   *
   * @param num_rows    Number of rows.
   * @param num_columns Number of columns.
   * @param value       Value assigned to every element.
   */
  matrix(std::size_t num_rows, std::size_t num_columns, T const &value);

  /** @brief Return the number of rows. */
  std::size_t num_rows() const;

  /** @brief Return the number of columns. */
  std::size_t num_columns() const;

  /**
   * @brief Read-only element access.
   *
   * @param row    Row index (must be < num_rows()).
   * @param column Column index (must be < num_columns()).
   * @return Const reference to the element at (row, column).
   */
  T const &operator()(std::size_t row, std::size_t column) const;

  /**
   * @brief Read-write element access.
   *
   * @param row    Row index (must be < num_rows()).
   * @param column Column index (must be < num_columns()).
   * @return Reference to the element at (row, column).
   */
  T &operator()(std::size_t row, std::size_t column);

  /**
   * @brief Return a new matrix that is the transpose of this matrix.
   *
   * The returned matrix has num_columns() rows and num_rows() columns and
   * inherits the same delimiter setting.
   *
   * @return Transposed copy of this matrix.
   */
  matrix<T> transpose() const;

  /**
   * @brief Set the field delimiter used for stream I/O.
   *
   * @param delim Character that separates adjacent values in a row.
   */
  void set_delimiter(char delim);

  /** @brief Return the current field delimiter character. */
  char delimiter() const;

  /**
   * @brief Enable missing value handling for floating-point T.
   *
   * When enabled, the tokens NA, NaN, nan, ? and an empty field are stored as
   * quiet NaN. Any other non-numeric token is an error whether or not missing
   * values are allowed.
   */
  void set_allow_missing(bool allow);

  /**
   * @brief Read matrix dimensions and data from an input stream.
   *
   * Determines the number of rows and columns from the stream content. Each
   * line is one row and must contain the same number of fields. Every delimiter,
   * whichever character it is (space included), separates two fields, so
   * repeated delimiters, or a delimiter at the start or end of a line, enclose
   * empty fields. This differs from releases up to 2.2.2, which collapsed a run
   * of delimiters into one separator. Lines with no characters are skipped.
   *
   * @param is Input stream to read from.
   * @throws std::runtime_error If any row has a different field count than the
   *                            first, or a field is not a complete finite number
   *                            (and not an allowed missing token, see
   *                            set_allow_missing()).
   */
  void read_from(std::istream &is);

  /**
   * @brief Write the matrix to an output stream.
   *
   * Outputs each row as delimiter-separated values followed by a newline.
   * Elements of type unsigned char are promoted to unsigned int for
   * human-readable numeric output.
   *
   * @param os Output stream to write to.
   */
  void write_to(std::ostream &os) const;

private:
  std::size_t _num_rows;
  std::size_t _num_columns;
  std::valarray<T> _data;
  bool _allow_missing = false;
  char _delimiter = '\t';
};

template <typename T> matrix<T>::matrix() : matrix(0, 0) {}

template <typename T>
matrix<T>::matrix(std::size_t num_rows, std::size_t num_columns)
    : _num_rows(num_rows), _num_columns(num_columns),
      _data(std::valarray<T>(num_rows * num_columns)) {}

template <typename T>
matrix<T>::matrix(std::size_t num_rows, std::size_t num_columns, T const &value)
    : _num_rows(num_rows), _num_columns(num_columns),
      _data(std::valarray<T>(value, num_rows * num_columns)) {}

template <typename T> std::size_t matrix<T>::num_rows() const { return _num_rows; }

template <typename T> std::size_t matrix<T>::num_columns() const { return _num_columns; }

template <typename T> T const &matrix<T>::operator()(std::size_t row, std::size_t column) const {
  assert(row < num_rows());
  assert(column < num_columns());
  return _data[row * num_columns() + column];
}

template <typename T> T &matrix<T>::operator()(std::size_t row, std::size_t column) {
  assert(row < num_rows());
  assert(column < num_columns());
  return _data[row * num_columns() + column];
}

template <typename T> matrix<T> matrix<T>::transpose() const {
  matrix<T> result(num_columns(), num_rows());
  result._delimiter = _delimiter;
  for (std::size_t row = 0; row < num_rows(); ++row) {
    result._data[std::slice(row, num_columns(), num_rows())] =
        _data[std::slice(row * num_columns(), num_columns(), 1)];
  }
  return result;
}

template <typename T> void matrix<T>::set_delimiter(char delim) { _delimiter = delim; }

template <typename T> void matrix<T>::set_allow_missing(bool allow) { _allow_missing = allow; }

template <typename T> char matrix<T>::delimiter() const { return _delimiter; }

/**
 * @brief Compare two matrices for equality.
 *
 * Two matrices are equal if they have the same dimensions and identical elements
 * at every position.
 *
 * @tparam U Element type.
 * @param lhs Left-hand matrix.
 * @param rhs Right-hand matrix.
 * @return true if lhs and rhs have equal dimensions and equal elements; false otherwise.
 */
template <typename T> bool operator==(matrix<T> const &lhs, matrix<T> const &rhs) {
  if (lhs.num_rows() == rhs.num_rows() && lhs.num_columns() == rhs.num_columns()) {
    for (std::size_t i = 0; i < lhs.num_rows() * lhs.num_columns(); ++i) {
      if (lhs._data[i] != rhs._data[i]) {
        return false;
      }
    }
    return true;
  } else {
    return false;
  }
}

template <typename T> void matrix<T>::write_to(std::ostream &os) const {
  std::string delim_str(1, _delimiter);
  for (std::size_t row = 0; row < num_rows(); ++row) {
    if (std::is_same<T, unsigned char>::value) {
      std::copy(&_data[row * num_columns()], &_data[(row + 1) * num_columns() - 1],
                std::ostream_iterator<unsigned int>(os, delim_str.c_str()));
      os << static_cast<unsigned int>(_data[(row + 1) * num_columns() - 1]);
    } else {
      std::copy(&_data[row * num_columns()], &_data[(row + 1) * num_columns() - 1],
                std::ostream_iterator<T>(os, delim_str.c_str()));
      os << _data[(row + 1) * num_columns() - 1];
    }
    os << '\n';
  }
}

template <typename T> void matrix<T>::read_from(std::istream &is) {
  // Parsing is shared with the dataset loaders (detail::read_rows). Uses a
  // vector for efficient dynamic growth, converts to valarray at end.
  std::vector<T> buffer;
  buffer.reserve(256);
  auto const [rows, columns] = detail::read_rows(is, _delimiter, _allow_missing, 0, buffer);
  _num_rows = rows;
  _num_columns = columns;

  // Convert buffer to valarray for slice-based operations (transpose)
  _data.resize(buffer.size());
  std::copy(buffer.begin(), buffer.end(), std::begin(_data));
}

/**
 * @brief Write a matrix to an output stream.
 *
 * Delegates to matrix::write_to().
 *
 * @tparam T Element type.
 * @param os Output stream.
 * @param m  Matrix to write.
 * @return Reference to @p os.
 */
template <typename T> std::ostream &operator<<(std::ostream &os, matrix<T> const &m) {
  m.write_to(os);
  return os;
}

/**
 * @brief Read a matrix from an input stream.
 *
 * Delegates to matrix::read_from().
 *
 * @tparam T Element type.
 * @param is Input stream.
 * @param m  Matrix to populate.
 * @return Reference to @p is.
 */
template <typename T> std::istream &operator>>(std::istream &is, matrix<T> &m) {
  m.read_from(is);
  return is;
}

#endif

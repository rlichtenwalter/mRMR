`attribute_information<T>::num_values()` returns `std::size_t` instead of `T`, so an attribute with 256 values (255 plus missing) is counted correctly.

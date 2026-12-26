/*
 * Rank filter which moves the footprint over sorted elements.
 *
 * The output is computed in tiles. All elements of the input which are needed
 * for a tile are sorted, and each element is replaced by its position in the
 * sorted order. The elements under the footprint are then a set of distinct
 * integers, which is stored as an array of bits.
 *
 * When the footprint moves by one element, only the elements at its edges have
 * to be added to the set or removed from it, and the element with the requested
 * rank is close to the previous one. So the time does not grow with the number
 * of elements in the footprint, but with the number of elements at its edges.
 *
 * Updating a histogram while the window moves was proposed by T. Huang, G. Yang
 * and G. Tang, "A fast two-dimensional median filtering algorithm", IEEE Trans.
 * Acoust., Speech, Signal Process. 27, 13 (1979). To replace the elements of a
 * block by their positions in the sorted order, and to store the window as an
 * array of bits, is the method of J. Suomela's program for two-dimensional
 * medians, https://github.com/suomela/mf2d.
 */

#include "ni_support.h"
extern "C" {
#include "ni_filters.h"
}

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

typedef std::vector<npy_intp> Index;
typedef void (*StoreFunction)(char *, double);

/*
 * Functions for a data type. The values are sorted as unsigned integers, their
 * keys, which have the same order. NaNs are larger than other values, as in
 * np.sort.
 */
struct DataType {
    int size;
    npy_uint64 (*get_key)(const char *);
    /* Write the value with the given key. It is converted if the function is
       not NULL. */
    void (*write)(char *, npy_uint64, StoreFunction);
    StoreFunction store;
};

template <typename T>
struct Functions {
    typedef std::conditional_t<sizeof(T) <= 4, npy_uint32, npy_uint64> Bits;
    static constexpr npy_uint64 sign = npy_uint64(1) << (8 * sizeof(T) - 1);

    static npy_uint64 get_key(const char *input)
    {
        T value;
        std::memcpy(&value, input, sizeof(T));
        if constexpr (std::is_floating_point_v<T>) {
            Bits bits;
            std::memcpy(&bits, &value, sizeof(T));
            if (value != value) {
                return sign | (sign - 1);
            }
            return bits & sign ? Bits(~bits) : bits | sign;
        } else {
            return npy_uint64(value) + (std::is_signed_v<T> ? sign : 0);
        }
    }

    static void write(char *output, npy_uint64 key, StoreFunction convert)
    {
        T value;
        if constexpr (std::is_floating_point_v<T>) {
            const Bits bits = Bits(key & sign ? key ^ sign : ~key);
            std::memcpy(&value, &bits, sizeof(T));
        } else {
            value = T(key - (std::is_signed_v<T> ? sign : 0));
        }
        if (convert) {
            convert(output, double(value));
        } else {
            std::memcpy(output, &value, sizeof(T));
        }
    }

    static void store(char *output, double value)
    {
        T result;
        if constexpr (std::is_unsigned_v<T>) {
            /* avoid undefined behaviour of float -> unsigned conversions */
            result = value > -1. ? T(value) : T(-T(-value));
        } else {
            result = T(value);
        }
        std::memcpy(output, &result, sizeof(T));
    }
};

/* Returns false if the data type is not supported. */
bool get_data_type(int type, DataType *result)
{
    switch (type) {
#define CASE_TYPE(_TYPE, _type)                                             \
        case _TYPE:                                                         \
            *result = {sizeof(_type), Functions<_type>::get_key,            \
                       Functions<_type>::write, Functions<_type>::store};   \
            return true
        CASE_TYPE(NPY_BOOL, npy_bool);
        CASE_TYPE(NPY_UBYTE, npy_ubyte);
        CASE_TYPE(NPY_USHORT, npy_ushort);
        CASE_TYPE(NPY_UINT, npy_uint);
        CASE_TYPE(NPY_ULONG, npy_ulong);
        CASE_TYPE(NPY_ULONGLONG, npy_ulonglong);
        CASE_TYPE(NPY_BYTE, npy_byte);
        CASE_TYPE(NPY_SHORT, npy_short);
        CASE_TYPE(NPY_INT, npy_int);
        CASE_TYPE(NPY_LONG, npy_long);
        CASE_TYPE(NPY_LONGLONG, npy_longlong);
        CASE_TYPE(NPY_FLOAT, npy_float);
        CASE_TYPE(NPY_DOUBLE, npy_double);
#undef CASE_TYPE
        default:
            return false;
    }
}

/* A set of small integers which can find its element with a given rank. */
class RankedSet {
    std::vector<npy_uint64> words;
    std::size_t current; /* the word where the last search ended */
    npy_intp preceding;  /* number of elements in the words before it */

    static int count(npy_uint64 x)
    {
        x -= (x >> 1) & 0x5555555555555555u;
        x = (x & 0x3333333333333333u) + ((x >> 2) & 0x3333333333333333u);
        x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fu;
        return int((x * 0x0101010101010101u) >> 56);
    }

public:
    /* Make the set empty. The elements will be less than n. */
    void clear(std::size_t n)
    {
        words.assign(n / 64 + 1, 0);
        current = 0;
        preceding = 0;
    }

    /* Add (sign = 1) or remove (sign = -1) the elements at the offsets. */
    void update(const npy_uint32 *elements, const Index &offsets, int sign)
    {
        npy_uint64 *const bits = words.data();
        const std::size_t end = 64 * current;
        npy_intp changed = 0;

        for (npy_intp offset : offsets) {
            const npy_uint32 i = elements[offset];
            bits[i / 64] ^= npy_uint64(1) << (i % 64);
            changed += i < end;
        }
        preceding += sign * changed;
    }

    /* The set must have more than rank elements. */
    std::size_t find(npy_intp rank)
    {
        while (preceding > rank) {
            preceding -= count(words[--current]);
        }
        for (;;) {
            int n = count(words[current]);
            if (preceding + n > rank) {
                break;
            }
            preceding += n;
            current++;
        }
        npy_uint64 word = words[current];
        for (npy_intp i = preceding; i < rank; i++) {
            word &= word - 1; /* clear the lowest bit */
        }
        return 64 * current + count((word & (~word + 1)) - 1);
    }
};

struct Axis {
    npy_intp size;      /* of the input and the output */
    npy_intp footprint; /* size of the footprint */
    npy_intp before;    /* size of the part of it before the output element */
    npy_intp tile;      /* maximal size of a tile of the output */
    npy_intp in_stride, out_stride, block_stride, tile_stride;
    /* The elements of the input in the current block, -1 for the constant
       value. */
    Index source;
    /* Offsets in the block of the elements which the footprint leaves and
       enters when it moves forward. */
    Index leaves, enters;
    /* The current tile and the position in it. */
    npy_intp start, length, position, step;
};

struct Filter {
    const char *input;
    char *output;
    DataType type;         /* of the input */
    StoreFunction convert; /* NULL if the output has the same type */
    NI_ExtendMode mode;
    npy_uint64 cval; /* key of the constant value */
    npy_intp rank;
    std::vector<Axis> axes;
    /* The axes, first the one where the fewest elements change when the
       footprint moves. */
    std::vector<Axis *> path;
    Index footprint; /* offsets of its elements in the block */
    npy_intp block_size, tile_size;
};

/* The element of an axis with n elements at a coordinate which can be outside
   of it, or -1 for the constant value. */
npy_intp extend(npy_intp i, npy_intp n, NI_ExtendMode mode)
{
    npy_intp period = n;

    if (i >= 0 && i < n) {
        return i;
    }
    switch (mode) {
        case NI_EXTEND_NEAREST:
            return i < 0 ? 0 : n - 1;
        case NI_EXTEND_REFLECT:
            period = 2 * n;
            break;
        case NI_EXTEND_MIRROR:
            period = std::max<npy_intp>(2 * n - 2, 1);
            break;
        case NI_EXTEND_WRAP:
        case NI_EXTEND_GRID_WRAP:
            break;
        default:
            return -1;
    }
    i %= period;
    if (i < 0) {
        i += period;
    }
    if (i >= n) {
        i = mode == NI_EXTEND_MIRROR ? period - i : period - 1 - i;
    }
    return i;
}

/* Go to the next index in C order. Returns false after the last one. */
bool next_index(npy_intp *index, const npy_intp *shape, int ndim)
{
    for (int i = ndim - 1; i >= 0; i--) {
        if (++index[i] < shape[i]) {
            return true;
        }
        index[i] = 0;
    }
    return false;
}

/*
 * Choose the size of the tiles. The blocks of two tiles overlap, so with larger
 * tiles fewer elements are sorted twice, but the block should fit in the cache.
 * Returns the number of elements which are sorted per element of the output.
 */
double set_tile_sizes(std::vector<Axis> &axes, npy_intp footprint_size)
{
    const double limit = std::max(16384., 4. * footprint_size);
    double ratio = 1;

    for (Axis &axis : axes) {
        axis.tile = 1;
    }
    /* use complete cache lines */
    axes.back().tile = std::min<npy_intp>(axes.back().size, 16);
    for (;;) {
        Axis *best = NULL;
        double block = 1, best_ratio = 1;
        for (Axis &axis : axes) {
            double extent = double(axis.tile + axis.footprint - 1);
            block *= extent;
            if (axis.tile < axis.size && extent / axis.tile > best_ratio) {
                best = &axis;
                best_ratio = extent / axis.tile;
            }
        }
        if (best == NULL) {
            break;
        }
        npy_intp tile = std::min(2 * best->tile, best->size);
        block *= double(tile + best->footprint - 1) /
                 double(best->tile + best->footprint - 1);
        if (block > limit) {
            break;
        }
        best->tile = tile;
    }
    for (Axis &axis : axes) {
        ratio *= double(axis.tile + axis.footprint - 1) / axis.tile;
    }
    return ratio;
}

/* Set the members of the filter which depend on the footprint and the tiles. */
void set_offsets(Filter &filter, const npy_bool *footprint)
{
    std::vector<Axis> &axes = filter.axes;
    const int ndim = int(axes.size());
    Index index(ndim, 0), shape(ndim);

    filter.block_size = filter.tile_size = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        shape[i] = axes[i].footprint;
        axes[i].block_stride = filter.block_size;
        axes[i].tile_stride = filter.tile_size;
        filter.block_size *= axes[i].tile + axes[i].footprint - 1;
        filter.tile_size *= axes[i].tile;
    }
    do {
        if (*footprint) {
            npy_intp offset = 0, stride = 1;
            for (int i = ndim - 1; i >= 0; i--) {
                offset += index[i] * axes[i].block_stride;
            }
            filter.footprint.push_back(offset);
            for (int i = ndim - 1; i >= 0; i--) {
                if (index[i] == 0 || !footprint[-stride]) {
                    axes[i].leaves.push_back(offset);
                }
                if (index[i] == shape[i] - 1 || !footprint[stride]) {
                    axes[i].enters.push_back(offset);
                }
                stride *= shape[i];
            }
        }
        footprint++;
    } while (next_index(index.data(), shape.data(), ndim));

    for (int i = ndim - 1; i >= 0; i--) {
        std::size_t j = 0;
        while (j < filter.path.size() &&
               filter.path[j]->enters.size() <= axes[i].enters.size()) {
            j++;
        }
        filter.path.insert(filter.path.begin() + j, &axes[i]);
    }
}

template <typename Key>
struct Element {
    Key key;
    npy_uint32 position; /* in the block */
};

/* Least significant digit radix sort of keys with the given number of bytes. */
template <typename Key>
void radix_sort(std::vector<Element<Key>> &elements,
                std::vector<Element<Key>> &buffer, std::size_t n, int bytes)
{
    std::size_t counts[sizeof(Key)][256] = {};

    for (std::size_t i = 0; i < n; i++) {
        for (int d = 0; d < bytes; d++) {
            counts[d][(elements[i].key >> (8 * d)) & 255]++;
        }
    }
    for (int d = 0; d < bytes; d++) {
        if (counts[d][(elements[0].key >> (8 * d)) & 255] == n) {
            continue; /* all keys have the same digit */
        }
        std::size_t start = 0;
        for (std::size_t &count : counts[d]) {
            start += std::exchange(count, start);
        }
        for (std::size_t i = 0; i < n; i++) {
            buffer[counts[d][(elements[i].key >> (8 * d)) & 255]++] =
                elements[i];
        }
        elements.swap(buffer);
    }
}

/* Read the elements which are needed for the current tile. Returns their
   number. */
template <typename Key>
std::size_t read_block(const Filter &filter,
                       std::vector<Element<Key>> &elements)
{
    const int last = int(filter.axes.size()) - 1;
    const Axis &axis = filter.axes[last];
    Index index(last, 0), shape(last);
    std::size_t n = 0;

    for (int i = 0; i < last; i++) {
        shape[i] = filter.axes[i].length + filter.axes[i].footprint - 1;
    }
    do {
        const char *line = filter.input;
        npy_intp position = 0;
        for (int i = 0; i < last; i++) {
            const Axis &a = filter.axes[i];
            const npy_intp j = a.source[index[i]];
            line = line == NULL || j < 0 ? NULL : line + j * a.in_stride;
            position += index[i] * a.block_stride;
        }
        for (npy_intp i = 0; i < axis.length + axis.footprint - 1; i++) {
            const npy_intp j = axis.source[i];
            npy_uint64 key = filter.cval;
            if (line != NULL && j >= 0) {
                key = filter.type.get_key(line + j * axis.in_stride);
            }
            elements[n].key = Key(key);
            elements[n].position = npy_uint32(position + i);
            n++;
        }
    } while (next_index(index.data(), shape.data(), last));
    return n;
}

/*
 * Move the footprint to all positions in the current tile. The block contains
 * the positions of the elements in the sorted order, and the result is the
 * position of the element with the requested rank.
 */
void slide(const Filter &filter, const npy_uint32 *block, RankedSet &window,
           npy_uint32 *result)
{
    const std::vector<Axis *> &path = filter.path;

    for (Axis *axis : path) {
        axis->position = 0;
        axis->step = 1;
    }
    window.update(block, filter.footprint, 1);
    for (;;) {
        *result = npy_uint32(window.find(filter.rank));

        /* Go back and forth, so that every move is by one element. */
        std::size_t i = 0;
        while (i < path.size()) {
            const npy_intp position = path[i]->position + path[i]->step;
            if (position >= 0 && position < path[i]->length) {
                break;
            }
            path[i++]->step *= -1;
        }
        if (i == path.size()) {
            return;
        }
        Axis &axis = *path[i];
        const bool forward = axis.step > 0;
        window.update(block, forward ? axis.leaves : axis.enters, -1);
        block += axis.step * axis.block_stride;
        window.update(block, forward ? axis.enters : axis.leaves, 1);
        axis.position += axis.step;
        result += axis.step * axis.tile_stride;
    }
}

/* Write the output for the current tile. */
template <typename Key>
void write_tile(const Filter &filter, const std::vector<Element<Key>> &elements,
                const npy_uint32 *result)
{
    const int last = int(filter.axes.size()) - 1;
    const Axis &axis = filter.axes[last];
    Index index(last, 0), shape(last);

    for (int i = 0; i < last; i++) {
        shape[i] = filter.axes[i].length;
    }
    do {
        char *line = filter.output + axis.start * axis.out_stride;
        const npy_uint32 *line_result = result;
        for (int i = 0; i < last; i++) {
            const Axis &a = filter.axes[i];
            line += (a.start + index[i]) * a.out_stride;
            line_result += index[i] * a.tile_stride;
        }
        for (npy_intp i = 0; i < axis.length; i++) {
            filter.type.write(line + i * axis.out_stride,
                              elements[line_result[i]].key, filter.convert);
        }
    } while (next_index(index.data(), shape.data(), last));
}

template <typename Key>
void run(Filter &filter)
{
    std::vector<Axis> &axes = filter.axes;
    const int ndim = int(axes.size());
    std::vector<Element<Key>> elements(filter.block_size);
    std::vector<Element<Key>> buffer(filter.block_size);
    std::vector<npy_uint32> block(filter.block_size), result(filter.tile_size);
    RankedSet window;
    Index index(ndim, 0), shape(ndim);

    for (int i = 0; i < ndim; i++) {
        shape[i] = (axes[i].size - 1) / axes[i].tile + 1;
    }
    do {
        for (int i = 0; i < ndim; i++) {
            Axis &axis = axes[i];
            axis.start = index[i] * axis.tile;
            axis.length = std::min(axis.tile, axis.size - axis.start);
            axis.source.resize(axis.length + axis.footprint - 1);
            for (std::size_t j = 0; j < axis.source.size(); j++) {
                axis.source[j] = extend(axis.start - axis.before + npy_intp(j),
                                        axis.size, filter.mode);
            }
        }
        const std::size_t n = read_block(filter, elements);
        radix_sort(elements, buffer, n, filter.type.size);
        for (std::size_t i = 0; i < n; i++) {
            block[elements[i].position] = npy_uint32(i);
        }
        window.clear(n);
        slide(filter, block.data(), window, result.data());
        write_tile(filter, elements, result.data());
    } while (next_index(index.data(), shape.data(), ndim));
}

} /* namespace */

/*
 * Returns 1 if the output is computed, 0 if there is an error, and -1 if
 * nothing is done because selecting from every window separately is faster.
 */
extern "C" int
NI_SlidingRankFilter(PyArrayObject *input, int rank, PyArrayObject *footprint,
                     npy_intp filter_size, PyArrayObject *output,
                     NI_ExtendMode mode, double cvalue, npy_intp *origins)
{
    const npy_intp footprint_size = PyArray_SIZE(footprint);
    Filter filter;
    DataType output_type;
    char cval[sizeof(npy_uint64)];
    int result = 1;
    NPY_BEGIN_THREADS_DEF;

    if (PyArray_NDIM(input) == 0 || PyArray_SIZE(input) == 0 ||
        !get_data_type(PyArray_TYPE(input), &filter.type) ||
        !get_data_type(PyArray_TYPE(output), &output_type)) {
        return -1;
    }
    filter.input = PyArray_BYTES(input);
    filter.output = PyArray_BYTES(output);
    filter.convert = output_type.store;
    if (PyArray_EquivTypenums(PyArray_TYPE(input), PyArray_TYPE(output))) {
        filter.convert = NULL;
    }
    filter.type.store(cval, cvalue);
    filter.cval = filter.type.get_key(cval);
    filter.mode = mode;
    filter.rank = rank;

    NPY_BEGIN_THREADS;
    try {
        std::vector<Axis> &axes = filter.axes;
        axes.resize(PyArray_NDIM(input));
        for (std::size_t i = 0; i < axes.size(); i++) {
            axes[i].size = PyArray_DIM(input, int(i));
            axes[i].footprint = PyArray_DIM(footprint, int(i));
            axes[i].before = axes[i].footprint / 2 + origins[i];
            axes[i].in_stride = PyArray_STRIDE(input, int(i));
            axes[i].out_stride = PyArray_STRIDE(output, int(i));
        }
        /* Selecting from every window separately visits all elements in the
           window and, for every position near the borders, all elements of the
           footprint array. Sorting one element takes about as long as visiting
           10, so this is only slower for tiny footprints. */
        double visited = double(footprint_size);
        for (const Axis &axis : axes) {
            visited *= std::min(1., double(axis.footprint) / axis.size);
        }
        visited += filter_size;
        if (10 * set_tile_sizes(axes, footprint_size) > visited) {
            result = -1;
        } else {
            double block = 1;
            for (const Axis &axis : axes) {
                block *= double(axis.tile + axis.footprint - 1);
            }
            if (block > std::numeric_limits<npy_int32>::max()) {
                throw std::bad_alloc();
            }
            set_offsets(filter, (const npy_bool *)PyArray_DATA(footprint));
            if (filter.type.size <= 4) {
                run<npy_uint32>(filter);
            } else {
                run<npy_uint64>(filter);
            }
        }
    } catch (const std::exception &) { /* bad_alloc or length_error */
        result = 0;
    }
    NPY_END_THREADS;
    if (result == 0) {
        PyErr_NoMemory();
    }
    return result;
}

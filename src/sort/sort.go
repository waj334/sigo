// Package sort provides primitives for sorting slices and user-defined
// collections.
//
// SiGo's sort is written for small targets: nothing allocates (beyond the
// swap closure of Slice and SliceStable), and nothing recurses deeply. Sort
// is a heapsort with an insertion sort for short ranges; Stable is an
// in-place insertion sort plus SymMerge, as in Go's sort package.
package sort

// An implementation of Interface can be sorted by the routines in this
// package. The methods refer to elements of the underlying collection by
// integer index.
type Interface interface {
	// Len is the number of elements in the collection.
	Len() int
	// Less reports whether the element with index i must sort before the
	// element with index j.
	Less(i, j int) bool
	// Swap swaps the elements with indexes i and j.
	Swap(i, j int)
}

// Sort sorts data in ascending order as determined by the Less method. It
// makes one call to data.Len to determine n and O(n*log(n)) calls to
// data.Less and data.Swap. The sort is not guaranteed to be stable.
func Sort(data Interface) {
	sortRange(data, data.Len())
}

// sorter is the part of Interface the algorithms use. They are generic over
// it so that Sort(Interface) calls the interface directly and Slice uses a
// value type, without allocating method-value closures.
type sorter interface {
	Less(i, j int) bool
	Swap(i, j int)
}

// insertionSortLimit is the length up to which insertion sort is used.
const insertionSortLimit = 12

func sortRange[D sorter](data D, n int) {
	if n <= insertionSortLimit {
		insertionSort(0, n, data)
		return
	}
	heapSort(data, n)
}

func insertionSort[D sorter](a, b int, data D) {
	for i := a + 1; i < b; i++ {
		for j := i; j > a && data.Less(j, j-1); j-- {
			data.Swap(j, j-1)
		}
	}
}

// siftDown implements the heap property on [0, n) starting at root.
func siftDown[D sorter](root, n int, data D) {
	for {
		child := 2*root + 1
		if child >= n {
			return
		}
		if child+1 < n && data.Less(child, child+1) {
			child++
		}
		if !data.Less(root, child) {
			return
		}
		data.Swap(root, child)
		root = child
	}
}

func heapSort[D sorter](data D, n int) {
	for i := (n - 1) / 2; i >= 0; i-- {
		siftDown(i, n, data)
	}
	for i := n - 1; i > 0; i-- {
		data.Swap(0, i)
		siftDown(0, i, data)
	}
}

// IsSorted reports whether data is sorted.
func IsSorted(data Interface) bool {
	n := data.Len()
	for i := n - 1; i > 0; i-- {
		if data.Less(i, i-1) {
			return false
		}
	}
	return true
}

type reverse struct {
	// This embedded Interface permits Reverse to use the methods of
	// another Interface implementation.
	Interface
}

// Less returns the opposite of the embedded implementation's Less method.
func (r reverse) Less(i, j int) bool {
	return r.Interface.Less(j, i)
}

// Reverse returns the reverse order for data.
func Reverse(data Interface) Interface {
	return &reverse{data}
}

// Stable sorts data in ascending order as determined by the Less method,
// while keeping the original order of equal elements. It makes one call to
// data.Len to determine n, O(n*log(n)) calls to data.Less and
// O(n*log(n)*log(n)) calls to data.Swap.
func Stable(data Interface) {
	stableRange(data, data.Len())
}

func stableRange[D sorter](data D, n int) {
	blockSize := 20 // must be > 0
	a, b := 0, blockSize
	for b <= n {
		insertionSort(a, b, data)
		a = b
		b += blockSize
	}
	insertionSort(a, n, data)

	for blockSize < n {
		a, b = 0, 2*blockSize
		for b <= n {
			symMerge(a, a+blockSize, b, data)
			a = b
			b += 2 * blockSize
		}
		if m := a + blockSize; m < n {
			symMerge(a, m, n, data)
		}
		blockSize *= 2
	}
}

// symMerge merges the two sorted subsequences data[a:m] and data[m:b] using
// the SymMerge algorithm from Pok-Son Kim and Arne Kutzner, "Stable Minimum
// Storage Merging by Symmetric Comparisons", in Susanne Albers and Tomasz
// Radzik, editors, Algorithms - ESA 2004, volume 3221 of Lecture Notes in
// Computer Science, pages 714-723. Springer, 2004.
func symMerge[D sorter](a, m, b int, data D) {
	if m-a == 1 {
		// Binary search for the lowest index i such that data[i] >= data[a]
		// for b > i >= m, then rotate data[a] into place.
		i, j := m, b
		for i < j {
			h := int(uint(i+j) >> 1)
			if data.Less(h, a) {
				i = h + 1
			} else {
				j = h
			}
		}
		for k := a; k < i-1; k++ {
			data.Swap(k, k+1)
		}
		return
	}
	if b-m == 1 {
		// Binary search for the lowest index i such that data[i] > data[m]
		// for m > i >= a, then rotate data[m] into place.
		i, j := a, m
		for i < j {
			h := int(uint(i+j) >> 1)
			if !data.Less(m, h) {
				i = h + 1
			} else {
				j = h
			}
		}
		for k := m; k > i; k-- {
			data.Swap(k, k-1)
		}
		return
	}

	mid := int(uint(a+b) >> 1)
	n := mid + m
	var start, r int
	if m > mid {
		start = n - b
		r = mid
	} else {
		start = a
		r = m
	}
	p := n - 1

	for start < r {
		c := int(uint(start+r) >> 1)
		if !data.Less(p-c, c) {
			start = c + 1
		} else {
			r = c
		}
	}

	end := n - start
	if start < m && m < end {
		rotate(start, m, end, data)
	}
	if a < start && start < mid {
		symMerge(a, start, mid, data)
	}
	if mid < end && end < b {
		symMerge(mid, end, b, data)
	}
}

// swapRange swaps data[a:a+n] with data[b:b+n].
func swapRange[D sorter](a, b, n int, data D) {
	for i := 0; i < n; i++ {
		data.Swap(a+i, b+i)
	}
}

// rotate rotates two consecutive blocks u = data[a:m] and v = data[m:b] in
// data: data[a:b] = u v becomes v u.
func rotate[D sorter](a, m, b int, data D) {
	i := m - a
	j := b - m
	for i != j {
		if i > j {
			swapRange(m-i, m, j, data)
			i -= j
		} else {
			swapRange(m-i, m+j-i, i, data)
			j -= i
		}
	}
	// i == j
	swapRange(m-i, m, i, data)
}

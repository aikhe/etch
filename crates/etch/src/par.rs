//! Thin parallelism shims that fall back to sequential iteration without the `parallel` feature.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Runs `f(index, chunk)` over `chunk`-sized slices of `data`.
pub fn chunks_mut<T: Send>(
    data: &mut [T],
    chunk: usize,
    f: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    let chunk = chunk.max(1);
    #[cfg(feature = "parallel")]
    data.par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(i, c)| f(i, c));
    #[cfg(not(feature = "parallel"))]
    data.chunks_mut(chunk)
        .enumerate()
        .for_each(|(i, c)| f(i, c));
}

/// Maps `0..n` through `f`, preserving order.
pub fn map_range<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync + Send) -> Vec<R> {
    #[cfg(feature = "parallel")]
    {
        (0..n).into_par_iter().map(f).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..n).map(f).collect()
    }
}

/// `map_range` for a few items of very different `size`, started largest first so a big one
/// never runs alone at the end.
pub fn map_largest_first<R: Send>(
    n: usize,
    size: impl Fn(usize) -> usize,
    f: impl Fn(usize) -> R + Sync + Send,
) -> Vec<R> {
    #[cfg(feature = "parallel")]
    {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_cached_key(|&i| std::cmp::Reverse(size(i)));
        let mut out: Vec<(usize, R)> = order.into_iter().par_bridge().map(|i| (i, f(i))).collect();
        out.sort_unstable_by_key(|&(i, _)| i);
        out.into_iter().map(|(_, r)| r).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = size;
        (0..n).map(f).collect()
    }
}

/// Splits `0..n` into contiguous blocks and maps each block range, preserving order.
pub fn map_blocks<R: Send>(
    n: usize,
    f: impl Fn(std::ops::Range<usize>) -> R + Sync + Send,
) -> Vec<R> {
    const BLOCK: usize = 16_384;
    let blocks = n.div_ceil(BLOCK);
    map_range(blocks, |b| f(b * BLOCK..((b + 1) * BLOCK).min(n)))
}

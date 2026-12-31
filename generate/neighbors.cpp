// For each prefix, find related training windows. The next query token is never
// read. The suffix array is sorted by token at offset 0, -1, ... -4, then by
// position.
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
extern "C" void match(int count, const uint16_t *query, const uint16_t *train,
                      const int *order, int size, bool exclude, int *indices,
                      uint8_t *features) {
  for (int row = 0; row < count; row++) {
    for (int t = 1; t < 63; t++) {
      int q = 64 * row + t;
      int lo = 0, hi = size, depth = 0, xs[8] = {}, num = 0, total = 0;
      for (int j = 0; j < 5 && j <= t && query[q - j] > 0; j++) {
        int key = query[q - j];
        auto word = [&](int k) {
          int p = order[k];
          return (p % 64 < j) ? 0 : int(train[p - j]);
        };
        int l = lo, r = hi;
        while (l < r) {
          int m = (l + r) / 2;
          if (word(m) < key)
            l = m + 1;
          else
            r = m;
        }
        lo = l;
        r = hi;
        while (l < r) {
          int m = (l + r) / 2;
          if (word(m) <= key)
            l = m + 1;
          else
            r = m;
        }
        hi = l;
        if (lo == hi)
          break;
        if (j == 0)
          continue;
        int buf[8], n = 0, tries = min(32, hi - lo);
        for (int s = 0; s < tries && n < 8; s++) {
          int p = order[lo + s * (hi - lo) / tries];
          if (exclude && p / 64 == row)
            continue;
          bool repeated = false;
          for (int k = 0; k < n; k++)
            if (buf[k] / 64 == p / 64)
              repeated = true;
          if (!repeated)
            buf[n++] = p;
        }
        if (!n)
          break;
        depth = j + 1;
        total = hi - lo;
        num = n;
        copy(buf, buf + n, xs);
      }
      for (int k = 0; k < num; k++) {
        int p = xs[k], agree = 0, overlap = 0;
        for (int a = 0; a < num; a++)
          agree += train[xs[a] + 1] == train[p + 1];
        for (int a = depth; a < depth + 8 && a <= t; a++) {
          int w = query[q - a];
          if (w < 50)
            continue;
          for (int b = depth; b < depth + 8 && b <= p % 64; b++)
            if (w == train[p - b]) {
              overlap++;
              break;
            }
        }
        const int pos = (63 * row + t) * 8 + k;
        indices[pos] = p;
        uint8_t *f = features + pos * 7;
        f[0] = 100;
        f[1] = (depth - 2) * 33;
        f[2] = min(100, int(log1p(total) * 10));
        f[3] = agree * 100 / num;
        f[4] = int(log1p(train[p + 1]) * 10);
        f[5] = min(100, overlap * 25);
        f[6] = int(log1p(query[q]) * 10);
      }
    }
  }
}

/**
 * xoshiro256** pseudo-random number generator (Blackman & Vigna, 2018),
 * implemented on pairs of unsigned 32-bit integers for speed.
 * Seeding uses splitmix64. A BigInt reference implementation is exported for tests.
 */

const MASK64 = (1n << 64n) - 1n;

/** splitmix64 step on BigInt state; returns [nextState, output]. */
export function splitmix64(state: bigint): [bigint, bigint] {
  const s = (state + 0x9e3779b97f4a7c15n) & MASK64;
  let z = s;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK64;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & MASK64;
  return [s, z ^ (z >> 31n)];
}

/** Expand a 64-bit seed into the four 64-bit xoshiro words via splitmix64. */
export function seedState(seed: bigint): bigint[] {
  let s = seed & MASK64;
  const out: bigint[] = [];
  for (let i = 0; i < 4; i++) {
    const [ns, z] = splitmix64(s);
    s = ns;
    out.push(z);
  }
  if (out.every((v): boolean => v === 0n)) out[0] = 1n;
  return out;
}

/** Fast generator. State: 8 uint32 (hi, lo) x 4. */
export class Xoshiro256 {
  private s = new Uint32Array(8);

  constructor(seed: number | bigint = 0) {
    this.setSeed(seed);
  }

  setSeed(seed: number | bigint): void {
    this.setState(seedState(BigInt(seed)));
  }

  setState(words: bigint[]): void {
    for (let i = 0; i < 4; i++) {
      this.s[2 * i] = Number((words[i] >> 32n) & 0xffffffffn);
      this.s[2 * i + 1] = Number(words[i] & 0xffffffffn);
    }
  }

  getState(): bigint[] {
    const out: bigint[] = [];
    for (let i = 0; i < 4; i++) out.push((BigInt(this.s[2 * i]) << 32n) | BigInt(this.s[2 * i + 1]));
    return out;
  }

  /** Next 64-bit output as [hi, lo] written into `out`. */
  nextPair(out: Uint32Array): void {
    const s = this.s;
    const s1h = s[2];
    const s1l = s[3];
    // x = s1 * 5 = (s1 << 2) + s1
    let xh = ((s1h << 2) | (s1l >>> 30)) >>> 0;
    let xl = (s1l << 2) >>> 0;
    let lo = (xl + s1l) >>> 0;
    let hi = (xh + s1h + (lo < xl ? 1 : 0)) >>> 0;
    // rotl(x, 7)
    xh = ((hi << 7) | (lo >>> 25)) >>> 0;
    xl = ((lo << 7) | (hi >>> 25)) >>> 0;
    // * 9 = (x << 3) + x
    const yh = ((xh << 3) | (xl >>> 29)) >>> 0;
    const yl = (xl << 3) >>> 0;
    lo = (yl + xl) >>> 0;
    hi = (yh + xh + (lo < yl ? 1 : 0)) >>> 0;
    out[0] = hi;
    out[1] = lo;
    // t = s1 << 17
    const th = ((s1h << 17) | (s1l >>> 15)) >>> 0;
    const tl = (s1l << 17) >>> 0;
    // s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3;
    s[4] ^= s[0];
    s[5] ^= s[1];
    s[6] ^= s[2];
    s[7] ^= s[3];
    s[2] ^= s[4];
    s[3] ^= s[5];
    s[0] ^= s[6];
    s[1] ^= s[7];
    // s2 ^= t
    s[4] ^= th;
    s[5] ^= tl;
    // s3 = rotl(s3, 45) = rotl(swap(s3), 13)
    const h3 = s[7];
    const l3 = s[6];
    s[6] = ((h3 << 13) | (l3 >>> 19)) >>> 0;
    s[7] = ((l3 << 13) | (h3 >>> 19)) >>> 0;
  }

  private tmp = new Uint32Array(2);

  /** Uniform double in [0, 1) from the top 53 bits. */
  nextDouble(): number {
    this.nextPair(this.tmp);
    return (this.tmp[0] * 2097152 + (this.tmp[1] >>> 11)) / 9007199254740992;
  }

  /** Uniform integer in [0, n). */
  nextInt(n: number): number {
    return Math.floor(this.nextDouble() * n);
  }

  /** Next raw 64-bit output as BigInt (tests). */
  nextBigInt(): bigint {
    this.nextPair(this.tmp);
    return (BigInt(this.tmp[0]) << 32n) | BigInt(this.tmp[1]);
  }
}

/** Reference (slow) BigInt implementation used to validate the fast one. */
export class Xoshiro256Reference {
  private s: bigint[];
  constructor(seed: bigint) {
    this.s = seedState(seed);
  }
  private static rotl(x: bigint, k: bigint): bigint {
    return ((x << k) | (x >> (64n - k))) & MASK64;
  }
  next(): bigint {
    const s = this.s;
    const result = (Xoshiro256Reference.rotl((s[1] * 5n) & MASK64, 7n) * 9n) & MASK64;
    const t = (s[1] << 17n) & MASK64;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = Xoshiro256Reference.rotl(s[3], 45n);
    return result;
  }
}

/**
 * Deterministic per-task seed: mixes a base seed with a stream index so that
 * subsample b always gets the same random stream, independent of how the work
 * is split between workers.
 */
export function streamSeed(baseSeed: number | bigint, stream: number): bigint {
  const mixed = (BigInt(baseSeed) ^ ((BigInt(stream + 1) * 0xd1342543de82ef95n) & MASK64)) & MASK64;
  return splitmix64(mixed)[1];
}

export function randomSeed(): number {
  const a = new Uint32Array(2);
  const c = (globalThis as { crypto?: { getRandomValues?: (x: Uint32Array) => void } }).crypto;
  if (c?.getRandomValues) c.getRandomValues(a);
  else {
    a[0] = Math.floor(Math.random() * 0xffffffff);
    a[1] = Math.floor(Math.random() * 0xffffffff);
  }
  return (a[0] % 0x1fffff) * 0x100000000 + a[1];
}

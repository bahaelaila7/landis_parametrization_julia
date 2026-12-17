# Draws by a key, the same in Julia and in the browser's engine (wasm/src/rng.rs): the key's words joined by "|" -> FNV-1a (64 bits) -> four words of
# splitmix64 -> the state of a Xoshiro. Julia's own `hash` changes between its versions, so a draw keyed by it cannot be repeated elsewhere.
"The 64-bit number of a key."
function key64(parts...)
  h = 0xcbf29ce484222325
  for b in codeunits(join(string.(parts), "|")); h = (h ⊻ UInt64(b)) * 0x00000100000001b3; end
  h
end
"The generator of a key."
function keyed_rng(parts...)
  x = key64(parts...)
  s = ntuple(4) do _
    x += 0x9e3779b97f4a7c15; z = x
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9; z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb; z ⊻ (z >> 31)
  end
  Random.Xoshiro(s...)
end

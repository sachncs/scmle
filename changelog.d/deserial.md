* **The C9 attack on kept stage products signs the envelope `Kept.save` writes**
  The deserialisation attack on `scmle.pipeline.products:Kept.load` sealed its
  tripwire with only the product name in the header, the format from before
  kept products carried their authenticated digest. `Kept.load` now refuses
  any header whose digest is not the one the stage record names, so the
  positive control never reached the unpickling sink and the C9 clause counted
  0 of 2 attacks at that site. The attack now names the digest, so the
  correctly signed tripwire reaches the sink again while the unsigned and
  wrong-key envelopes are still refused, and a new test shows a right-key
  envelope that names another digest, or none, is not unpickled.

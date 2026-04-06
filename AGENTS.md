# OPCDVL Notes

- Default privileged mode is `crop`.
- Same-response reuse is required: privileged branch scores the student's sampled response and does not roll out independently.
- Reverse KL remains the actor objective.
- Multimodal support is implemented in the copied `opcdvl/verl/**` mainline, not via a separate recipe trainer.
- Supported dataset contracts:
  - single-route prompt + image
  - paired `original_images` + `crop_images`

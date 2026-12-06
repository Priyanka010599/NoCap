# Validation & Renderer Manual Fixes Log

| Issue Discovered | Root Cause | Fix Applied | Verification |
|---|---|---|---|
| Pipe tag overlapped bridge jump arc | Pipe midpoint coincided with vertical crossover `x_mid` | Shifted horizontal pipe label by `-0.52` units when within `0.35` units of any `CrossingSpec` | `tests/test_geometry.py` (`0` bbox collisions) |
| Sensor bubble collided with upper row labels | Initial vertical offset placed sensor too close to row `r-1` | Increased `ROW_SPACING` to `2.4` and anchored sensors at `y + 0.92` with label above bubble | `validator.py` `bbox_collision` gate |
| Question leaked sensor tag ID | Early reading prompt embedded `sensor.id` while asking for tag | Split `sensor_tag_reading` into reading-only vs tag-only templates referencing `attached_to` | `tests/test_validator.py` `blind_text_filter` |
| Top-right legend overlapped title header on complex diagrams | Both title and legend were placed on `y = max_y - 0.38` | Anchored legend centered along bottom border (`y = 0.32`) and reduced header font to `8.5pt` | Visual inspection of `pid_complex_clean_01.png` |
| Chart legend overlapped bottom bar in `failure_taxonomy.png` | `loc="lower right"` sat inside the bar area | Moved legend outside below x-axis (`bbox_to_anchor=(0.5, -0.18), ncol=3`) | Visual inspection of `outputs/charts/failure_taxonomy.png` |

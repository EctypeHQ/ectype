# ADR-0017: Latitude and longitude are one place

**Status:** Accepted (2026-11-27). Adds the optional manifest section `model.coordinates`, written only when a pair is modelled, so fingerprints without one are unchanged byte for byte. Part of the next format version (`docs/format/README.md`, *Coordinate pairs*). Changes what `ectype.fit(df)`, `Profiler()` and `ectype profile` do for a table with coordinates.

## Context
A latitude and a longitude are the two halves of one location. Until now each was an ordinary numeric column: a marginal of its own, a slot in the joint model, and, in the chain copula (ADR-0008), a tree that predicts one from bins of the other and from every other column. Each generated coordinate is plausible on its own axis, and the pair often is not: points fall in the sea, in a lake, in the empty land between two towns. A classifier separates synthetic from real rows on the pair alone almost as well as on the whole row.

Measured on the protocol of the public benchmark (fit on 80% of the rows, generate as many, compare with the 20% holdout; `benchmarks/compete/harness/metrics.py`; the setup is under *Measurements*):

| table | rows (train) | classifier AUC, all columns | classifier AUC, the pair alone | the columns a one-feature classifier finds first |
| --- | --- | --- | --- | --- |
| California Housing, seeds 0, 1, 2 | 16,512 | 0.701, 0.720, 0.709 | 0.711, 0.711, 0.719 | longitude, latitude |
| street-level crime, London (public, 60,000 sampled) | 48,000 | 0.553 | 0.567 | Longitude, Latitude |
| dockless bike positions, Dublin (public, 60,000 sampled) | 48,000 | 0.798 | 0.811 | Longitude 0.67, Latitude |

On California Housing and on the bike table the pair alone is as easy to tell apart as the whole row: what gives the rows away is where they are. The chain copula sees a coordinate through 128 equal-probability bins of the other, and draws it from a mixture of normal densities in each leaf: a bin of latitude that spans the coast puts longitudes in the sea.

## Decision

### 1. A pair is found by its names and confirmed by every row
`profiling.coordinates.detect_pairs`. A pair is two columns whose names read as the two halves of one location:

- **Names.** A column name is split into words (at punctuation and at a lower-to-upper case change: `pickupLatitude` is `pickup latitude`). Exactly one word must be `lat` or `latitude`, and the partner has `lon`, `lng`, `long` or `longitude` in its place and the same other words: `lat`/`lon`, `Latitude`/`Longitude`, `pickup_lat`/`pickup_lng`, `LAT_DD`/`LONG_DD`. `northing` and `easting` make a *projected* pair the same way. The order of the columns and the case of the names do not matter; a table can have several pairs (`start_lat`/`start_lng` and `end_lat`/`end_lng`). A word that could belong to two partners (`lat`, `Lat` and `lon`) is reported and nothing is guessed. `x` and `y` are never read as a pair: they are too often something else.
- **Every row agrees.** Both columns are numeric features (not identifiers, constants, pseudonyms or reference keys), and on every row both are present or both are empty. A latitude lies within ±90 and a longitude within ±180 on every row. Neither column is constant. There are at least 30 distinct locations and enough rows for four cells (section 2). No tolerance for dirty rows applies (ADR-0015): a row with one half has no place in the model, and a value beyond ±90 is not a latitude.
- **What fails is said.** A candidate that fails one of these is not used, and `diagnostics["coordinates"]["not_selected"]` gives the columns and the reason: `one half is missing without the other on 80 row(s) (80 without 'latitude', 0 without 'longitude')`; `'latitude' has values beyond ±90, so it is not a latitude; the values look swapped with 'longitude' (declare the pair to model it anyway)`; `'latitude' has the role constant`; `12 distinct location(s); a pair needs 30`. A numeric column whose name reads as one half without a partner is listed too.

**Projected coordinates** (metres east and north, or any planar pair) are found by the names `northing`/`easting` and otherwise declared (section 6). The model is the same; only the scale of east-west distances differs (section 2). **Swapped columns** (a column named latitude that holds longitudes) fail the range test and are reported as swapped; the engine does not swap them back. **A constant coordinate** (every row on one meridian) makes no pair: the profiler already treats the column as a constant. **Missing halves** make no pair unless both halves are missing on the same rows; then the place has a missing-value indicator like any column, and a generated row has both halves or neither.

**A pair whose column belongs to an entity group stays in the group** (ADR-0013): a weather station's position on each of its readings is an attribute of the station, and the group gives every station one location, which a model of places cannot. The pair is then reported as not selected.

Detection runs with `structure="auto"` and not in the temporal pipeline (`temporal=`), whose models of series and panels were not looked at with places.

### 2. The points are divided into cells
`profiling.coordinates.fit_cells`. The source points are split recursively, k-d style:

- **A node is split across its wider side.** For a geographic pair, east-west distances are scaled by the cosine of the median latitude.
- **The cut is the roundest number in the gap next to the median**, strictly between the two rows that the gap separates, so a cut is never a row's value (the rule of ADR-0011's step functions). It is never finer than the policy's resolution of the pair (below); where a gap holds no multiple of the resolution (two neighbouring values of a column given at that precision), its midpoint is used. (A first version took the next multiple above the lower row, which is the upper row itself in that case, and refused it; on the bike table, whose latitudes have four decimals and a box from 0 to 60 degrees because of positions reported as 0, 0, that left 187 cells on one seed and a single cell on the other, and a classifier AUC of 0.90 and 0.99.) Gaps are tried from the median outward, and a cut must leave at least `min_rows` rows on each side. A node that no cut can divide is a cell.
- **`min_rows` is the policy's cell minimum and a fifth more**: `cell_min = max(min_category_support, rare_cell_min, 5)`, the chain copula's (ADR-0008), plus `max(1, ceil(cell_min / 5))`: 24 rows under `strict`, 12 under `standard`, 6 under `research`. A cell therefore holds between `min_rows` and `2 * min_rows - 1` rows (fewer than that cannot be divided) and is small where the points are dense.
- **The resolution of the pair** is the policy's significant digits counted on the extent of the box: `10 ** (floor(log10(extent)) - (significant_digits - 1))`. For California (a box 10 degrees high) that is 0.0001 degree under `standard` and 0.01 under `strict`. Counting the digits on the value itself would make a longitude near 0 (London) a hundred times finer than one near 120 (California).
- **The box** the cells tile is the range of the points rounded outward to one significant digit of its extent (California: latitudes 32 to 42, longitudes -130 to -110), clipped to ±90 and ±180 for a geographic pair. It reveals the range at the scale of the range, and no extreme.
- At most 65,536 cells per pair (a cap on the stored size, not reached on the tables below).

Cells are numbered along a depth-first walk of the tree, the first child first, so neighbours in that order are neighbours on the map.

### 3. The pair becomes one column: the place
The two columns leave the working frame and one hidden column takes the place of the first: `__place__<latitude>`, a number in `[0, 1)`. Cell `j` owns the interval `[F_j, F_j + w_j)`, where `w_j` is its share of the rows and `F_j` the shares before it; a source row in cell `j` has the place `F_j + w_j * u`, with `u` uniform (drawn from the fit seed). The place is uniform; it gets a marginal, an encoding, a missingness indicator when the pair has empty rows, and a slot in the joint model, like any numeric column. No other part of the engine knows it is special.

**The chain copula generates the place first** (`ChainCopula.fit(first=...)`, stored in its `params["first"]` and visible in its order). Every other column is then drawn given where the row is: as a predictor the place is seen through about one equal-probability bin per cell (`params["column_bins"]`: the number of cells, at least the chain's 128 and at most 4,096; see the addendum), each bin a cell or two of neighbours. A coordinate that the order puts last would itself be predicted from the other columns, and its leaves would describe the place as a smooth density over the curve of cells; generated first, the place has the cells' own shares. This was the largest single effect measured (section *Alternatives*: 0.760 with the place where the order put it, 0.609 with it first).

**The other joint models have no order to put the place first in.** Each describes all latent columns at once, so the place is one more column of its joint density, and the other columns depend on it only as far as that model's dependence reaches. The cells, the point masses and the drawing inside a cell are the same for every model, so generated points keep the outline whatever the joint model; what differs is how well the other columns follow where a row is:

| joint model | how it holds the place |
| --- | --- |
| `chain_copula` (the default) | generated first; every other column is drawn given the place |
| `gaussian_copula` | one correlation per pair of columns: a linear relation with a position along a curve of cells, which captures little |
| `forest_copula` | leaves of a forest over all latent columns: the place takes part in the splits like any column |
| `gaussian_mixture_copula` | components over all latent columns: a component can cover a region of places |
| `vine_copula` | pair copulas in the vine's own order, chosen from the data |
| `independent` | the place on its own: the other columns do not depend on it |
| `auto` | whichever of these is chosen |

With any model but the chain copula, both columns of the pair carry a note that says so (`coordinate pair modelled without conditioning: gaussian_copula has no generation order, so the place is one more column of its joint density and the other columns depend on it only as far as that model's dependence reaches (ADR-0017)`), and each entry of `diagnostics["coordinates"]["applied"]` records `joint` and `conditioning` (`"first"` or `"none"`); `tests/unit/test_coordinates.py::test_how_the_joint_model_holds_the_place_is_recorded` checks both for the chain copula, the Gaussian copula and the independent model.

### 4. A point is drawn inside its cell
`apply_coordinates`, right after the joint model is decoded and before every other step (transforms, orderings, calendars, sums, entity groups, derived columns):

1. The generated place picks its cell.
2. The point is drawn from the cell's density: a normal distribution with the mean and covariance of the cell's *core* rows, plus a variance of `LATTICE_VARIANCE = 16` squared steps of the source precision on each coordinate (a standard deviation of four steps; nothing for coordinates with many decimals).
3. A point outside the cell's box is drawn again, up to 16 times, then clipped to the box.
4. **A point mass.** When at least `cell_min` rows of a cell's core share one location (a dock, a station, a point that the publisher snaps records to), that location is kept exactly, with its share of the core (`atom`, `atom_share`), and the density of step 2 describes the core's other rows if there are at least `cell_min` of them (otherwise every point of the cell is the location). A generated point is the location with that probability. Without this the bike table lost its parked bikes: 58% of its holdout rows sit on a location that ten or more training rows share, the lattice variance spread them, and a one-feature classifier separated the latitude alone at 0.78 (0.53 before).
5. Each coordinate is rounded to the source's decimals (`ColumnSchema.decimals`), and a geographic pair is kept within ±90 and ±180.

**The core** of a cell is its rows without those farther than `TRIM_DISTANCE = 3` robust standard deviations from the cell's median (about the 99% point of a two-dimensional normal; the robust deviation of each coordinate is `max(1.4826 * MAD, 0.5 * sd)`), farthest first, as long as `cell_min` rows remain. Such rows still count in the cell's share; they take no part in where its points are drawn. On California 2,560 of 16,512 rows (15.5%) are left out, mostly the one to three outer rows of a cell; on the fabricated coast below 235 of 20,000.

**Why a normal density and not the rows.** A cell holds 12 to 23 rows under `standard`. A density with their mean and covariance follows the rows' outline at that scale and holds no row; drawing among the rows (as CART does in its leaves) would return source locations. Truncation to the cell keeps a cell on the coast from spilling into the sea by more than the cell itself does.

**Why the lattice variance.** California's coordinates have two decimals, so many rows share a location, and a dense cell's rows sit on two or three of them. A density that follows the rows that closely reproduces the counts of those few locations: with the cores' covariance widened four times and only rounding noise added (a variance of 1/12 step²), 58.2% of the generated rows equalled a training location where 54.2% of fresh holdout rows do, and locations held by five to nine training rows were matched twice as often as by fresh rows (6.0% against 3.3% of the rows). Four steps of the source precision spread each cell's points over its neighbourhood of locations, and the share of generated rows that equal a training location falls below that of fresh rows (section *Privacy*). Widening every cell's covariance instead (by two in standard deviation) brought the overall share down too, but put four times as many points in the sea of the fabricated coast (0.83% against 0.17%) and left the locations of five to nine rows as over-matched; a variance tied to the precision acts only where the coordinates repeat.

### 5. Where the pair sits among the other structure
The pair is decided before any other structure and leaves the two columns to itself: they take no part in computed columns (ADR-0011), sums (ADR-0014), calendars (ADR-0012), transforms and orderings (ADR-0005, ADR-0009). Decoded first, the two columns are available to everything after: a derived column or a constraint may use them. Their targets are built, sealed and validated on the source columns like those of any column. Entity groups take precedence (section 1). The calibrator skips the two columns (they have no parameter of their own); `mutate` refuses a request on either and says why; `merge` refuses fingerprints that have a pair. `ectype inspect` shows `one place with longitude` as the model of each column and the pairs in its summary; `ectype profile` prints `coordinates: (latitude, longitude) modelled as one place`; the profile report shows each column as computed, with its partner as input.

### 6. Turning it off, and declaring a pair
- `Profiler(coordinates="off")` (`ectype profile --no-coordinates`) models every column on its own, as before. So does `structure="off"`. `"auto"` is the default.
- `Profiler(coordinates=[("lat", "lon"), ...])` (`--coordinates lat,lon`, repeatable) models the pairs named, in that order (the first column is the latitude or northing), and detects no others. Any two numeric feature columns can be declared, projected coordinates in metres included; a declared pair is geographic when its values are within ±90 and ±180, projected otherwise. The checks of section 1 that are not about names or ranges still apply, and a declared pair that fails one is an error (`ProfilingError: coordinates: the declared pair ('latitude', 'longitude') cannot be modelled: one half is missing without the other on 1 row(s) ...`): the user stated it, so nothing is silently dropped. Declared pairs work with `structure="auto"` and `"confirmed"` (which detects none); with `"off"` they are a `ValueError`.
- `coordinates` enters `provenance.config` only when it is not `"auto"`, so the configuration of a fit without it is what it was.

### 7. What the manifest records
- `model.coordinates`: one `CoordinateSpec` per pair (`{latitude, longitude, latent, kind, method, decimals, bounds, smoothing, arrays, source}`; format in `docs/format/README.md`).
- With a joint model other than the chain copula, each column of a pair also carries the note of section 3 (modelled without conditioning), and `applied` records `joint` and `conditioning`.
- Each column of a pair carries a note: `modelled with 'longitude' as one place (ADR-0017, detected): 1010 cells of at least 12 rows; generated points are drawn inside the cells, never at a stored location`.
- `diagnostics["coordinates"]`: `applied` (per pair: columns, kind, source, cells, rows, `min_rows`, `cell_min`, the smallest and the median cell, the rows left out of the cores, the resolution and the box) and `not_selected` (columns and reason). Absent when nothing was found or considered.

## Privacy
A precise coordinate can be a home address. The design answers three questions: what the file holds, what the generated points reveal, and whether either is worse than before.

**What is stored**, per pair:

| stored | summarises | coarsening |
| --- | --- | --- |
| a split: its axis and its cut | at least `min_rows` rows on either side; the cut lies strictly between two rows | the policy's resolution of the pair (above) |
| a cell's share | its rows, at least `min_rows` | policy digits, then 10 bits |
| a cell's mean | its core, at least `cell_min` rows | a multiple of the policy's resolution |
| a cell's two standard deviations and their correlation | its core, at least `cell_min` rows, plus the lattice variance | policy digits and 10 bits; the correlation in steps of 2⁻¹⁰ |
| a cell's point mass: a location and its share | at least `cell_min` rows on exactly that location | the share: policy digits, 10 bits; the location is exact |
| the box | the range of all points | one significant digit of the extent, outward |

By policy:

| | `strict` | `standard` | `research` |
| --- | --- | --- | --- |
| rows in a cell, at least | 24 | 12 | 6 |
| rows a cell's density describes, at least | 20 | 10 | 5 |
| resolution of a mean and a cut, on a box 10 degrees high | 0.01 degree (about 1 km) | 0.0001 (about 10 m) | 0.000000001 |

No point of the source is stored other than a location that at least `cell_min` rows share; no extreme and no order statistic. `tests/unit/test_coordinates.py` audits fitted cells under the three policies against the rows they were fitted on: every cell holds `min_rows` rows and its core `cell_min`; every mean is a multiple of the resolution and no mean is a source point; no source point lies on a cut; the box contains no source value.

**What the generated points reveal.** The density of the cells: a town is where it is, a dense district has many generated points, a cell's points are spread like its rows. What they do not reveal:

- **An isolated location.** A row far from the others of its cell is left out of the cell's density (section 4), so no generated point is drawn near it. On a fabricated table with five homes each tens of kilometres from any other row, no point of 20,000 generated rows came within 0.05 degree of any of them, under each policy (test `test_isolated_locations_are_not_reproduced`).
- **A source location more often than chance.** Where coordinates have few decimals, a generated point equals a source location by chance as often as a fresh row of the same population does, and no more: the test `test_exact_matches_are_no_more_frequent_than_for_fresh_rows` fits a table at two decimals under each policy and checks, for locations held by one row and by fewer rows than the policy minimum, that the share of generated rows on them is at most the share of holdout rows plus two standard errors of the difference; under `strict` and `standard` it checks all locations together as well. Under `standard`: one row 6.6% of the generated rows against 6.6% of the holdout rows, fewer than ten 27.4% against 35.6%, any 80.3% against 80.4%; without the lattice variance the last is 81.5% and the test fails. `research` keeps a location that five rows share as a point mass, which its policy allows, and generated rows sit on training locations somewhat more often than fresh rows there (81.3% against 80.4%), all of the excess on locations of five rows or more. With coordinates of six decimals no generated pair equals a source pair. A location that at least `cell_min` rows of one cell share (a dock, a snapped crime location) is stored as a point mass and reproduced: a statement about that many rows, like a category label held by that many rows (`test_only_a_location_shared_by_the_policy_minimum_is_stored`; a location of `cell_min - 1` rows is never stored).
- **Membership.** Membership-inference AUC and distance to the closest record are in *Measurements*: on every table and seed the membership AUC stays within its interval of 0.5 and of its value before, and synthetic rows are farther from the training rows than holdout rows are.

**Why this is no less protective than before.** Before, the file held a marginal per coordinate (a quantile grid at the policy's resolution) and chain-copula leaves that describe at least `cell_min` rows; now it holds cells that describe at least `cell_min` rows each, and no marginal of either coordinate. The policy minimum is the same and every number is coarsened; the defaults of the policies are unchanged. The earlier model matched source locations less often (34.5% of the generated rows of California against 54.2% for fresh rows) only because it put points where no source point lies; measured against fresh rows of the same population, the new model is at or below chance, and what an attacker can read from the output is the density at the scale of a cell, which the earlier model's leaves of the same minimum size also described. `coordinates="off"` restores the earlier model for anyone who prefers it.

What this is not: differential privacy. A cell of twelve rows is a statement about twelve real rows.

## Measurements
**Protocol.** The harness of `benchmarks/compete` (`detection` and `privacy_suite` of `harness/metrics.py`, and its plain distance-to-closest-record), run from a script that splits, fits and scores: an 80/20 split by `numpy.random.default_rng(seed).permutation`, `Profiler(seed=seed)` on the training rows, `generate(n_train, seed=seed)`. *All columns* and *pair* are the classifier AUC (5-fold LightGBM, holdout rows against as many synthetic rows) on every column and on the two coordinates alone; *MIA* is the membership-inference AUC of Ectype's attack suite; *DCR* is the median distance from a synthetic row to its closest training row over the same for holdout rows (above 1: farther than fresh rows); *on a training location* is the share of synthetic rows whose pair equals a training pair (for holdout rows: in brackets). *Before* is the 0.1.0 engine, *after* the engine with this change. Two threads, while another long job ran on the machine, so the times are indicative. The two public tables: 60,000 rows sampled with seed 0 from the street-level crime file of the Metropolitan Police for July 2025 (data.police.uk, Open Government Licence; the crime identifier, the three constant columns and the empty context dropped; the location text and area columns are excluded by the profiler as free text, so the measured columns are the pair, the crime type and the outcome) and from the Moby dockless bike positions of Dublin for April 2022 (Dublin City Council, CC BY 4.0; the three timestamp columns dropped).

| table | seed | | all columns | pair | MIA (95% interval) | DCR | on a training location (holdout) | fit s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| California Housing | 0 | before | 0.701 | 0.711 | 0.504 (0.493 to 0.518) | 1.196 | 34.5% (54.2%) | 14.1 |
| | | **after** | **0.578** | **0.563** | 0.511 (0.497 to 0.523) | 1.097 | 51.9% | 15.4 |
| | 1 | before | 0.720 | 0.711 | 0.515 (0.504 to 0.528) | 1.202 | 33.1% (54.6%) | 13.1 |
| | | **after** | **0.598** | **0.551** | 0.507 (0.494 to 0.521) | 1.099 | 52.7% | 16.7 |
| | 2 | before | 0.709 | 0.719 | 0.505 (0.494 to 0.517) | 1.225 | 34.0% (54.6%) | 13.4 |
| | | **after** | **0.579** | **0.550** | 0.496 (0.485 to 0.509) | 1.096 | 52.0% | 17.0 |
| street-level crime, London | 0 | before | 0.553 | 0.567 | 0.502 (0.491 to 0.512) | 1.477 | 0.0% (73.4%) | 5.3 |
| | | **after** | **0.543** | **0.549** | 0.502 (0.491 to 0.513) | 1.234 | 14.4% | 7.7 |
| | 1 | before | 0.559 | 0.569 | 0.516 (0.504 to 0.526) | 1.505 | 0.0% (72.0%) | 5.7 |
| | | **after** | **0.551** | **0.552** | 0.516 (0.505 to 0.525) | 1.249 | 14.9% | 7.9 |
| dockless bikes, Dublin | 0 | before | 0.798 | 0.811 | 0.513 (0.502 to 0.522) | (155) | 46.2% (90.0%) | 13.2 |
| | | **after** | **0.646** | **0.576** | 0.508 (0.498 to 0.518) | (224) | 77.4% | 16.6 |
| | 1 | before | 0.799 | 0.806 | 0.505 (0.494 to 0.517) | (139) | 46.7% (89.6%) | 13.4 |
| | | **after** | **0.648** | **0.588** | 0.500 (0.491 to 0.512) | (266) | 77.6% | 17.9 |

**California Housing, mean of three seeds:** classifier AUC 0.710 to **0.585** (CART in the public benchmark: 0.576), the pair alone 0.714 to **0.555**; membership AUC 0.508 to 0.505. The cells are 1,006 to 1,013 per seed, two to four of them with a point mass. The columns a one-feature classifier finds first are now at 0.52 to 0.53, the coordinates among them; what remains is in how the columns combine.

**The crime table** was already hard to tell apart (0.553): London's points fill the city, and the profiler leaves out the location text and area codes, so the measured row is the pair, the crime type and the outcome. The pair alone falls from 0.567 to 0.549 and 0.569 to 0.552. Its locations are the points the publisher snaps crimes to: 337 and 346 cells have a point mass, and 14.4% and 14.9% of the generated rows sit on a training location, all of them locations that at least ten training rows share (no generated row is on a location of fewer: the breakdown by how many training rows hold a location is 0.0% for one, two to four and five to nine).

**The bike table**: 0.798 to 0.646 and 0.799 to 0.648. Parked bikes repeat their position, so 58% of the holdout rows sit on a location that ten or more training rows share; 63% of the generated rows do, and fewer generated than holdout rows sit on locations of fewer rows (4.3% against 6.8% for one row, 6.6% against 13.8% for two to four, 3.9% against 11.9% for five to nine). Its distance ratios are in brackets because half of its holdout rows are at distance 0 from a training row, which makes the ratio meaningless.

**Membership** stays within its interval of 0.5 on the first two tables and is unchanged on every table and seed within its noise. **Distance to the closest record**: synthetic rows stay farther from the training rows than holdout rows are (ratio above 1); on California the ratio falls from 1.20 to 1.10 because generated points are no longer in the sea, where no training row is.

**Fit time.** Fitting the cells takes 0.5 s on California's 16,512 rows and 1.7 to 2.0 s on 48,000 (a loop over the cells in Python; it grows with the number of rows); the rest of the fit is unchanged in kind, with one column fewer in the joint model. The times above were taken while another long job used the machine, two threads each; the differences between before and after (0 to 4 s) are within what that load moves.

### How sensitive the three judgements are
The constants were set on one seed (0) of California Housing, which is also a table of the public benchmark, and checked on its other two seeds and on the two other tables. Each of the three judgements was then measured at half and at double its value, seed 0, on the three tables. *Pair*, *all* and *MIA* as above; *location* is the share of generated rows on a training location, and *< 10* the share on a location that fewer than ten training rows share (holdout rows, for comparison: California 54.2% and 54.1%, crime 73.4% and 63.6%, bikes 90.0% and 32.5%).

| setting | California: pair / all / MIA | location / < 10 | crime: pair / all / MIA | location / < 10 | bikes: pair / all / MIA | location / < 10 |
| --- | --- | --- | --- | --- | --- | --- |
| **as adopted** | 0.563 / 0.578 / 0.511 | 51.9% / 51.6% | 0.549 / 0.543 / 0.502 | 14.4% / 0.0% | 0.576 / 0.646 / 0.508 | 77.4% / 14.8% |
| outlier cutoff 1.5 (rows left out: 4,529; 12,356; 5,252) | 0.552 / 0.574 / 0.511 | 52.6% / 52.2% | 0.555 / 0.547 / 0.502 | 14.6% / 0.0% | 0.574 / 0.648 / 0.508 | 78.0% / 15.3% |
| outlier cutoff 6 (rows left out: 204; 1,008; 726) | 0.555 / 0.578 / 0.511 | 51.3% / 51.0% | 0.551 / 0.542 / 0.501 | 13.4% / 0.0% | 0.579 / 0.650 / 0.508 | 76.5% / 14.7% |
| extra spread of 2 steps | 0.552 / 0.569 / 0.511 | **56.1% / 55.8%** | 0.548 / 0.540 / 0.502 | 14.3% / 0.0% | 0.553 / 0.646 / 0.508 | 81.1% / 18.8% |
| extra spread of 8 steps | 0.582 / 0.583 / 0.510 | 50.0% / 49.7% | 0.549 / 0.542 / 0.502 | 14.4% / 0.0% | 0.592 / 0.651 / 0.508 | 75.7% / 12.8% |
| `research`, point mass from 5 rows (as adopted) | 0.559 / 0.579 / 0.511 | 56.3% / 56.1% | 0.534 / 0.535 / 0.503 | 35.0% / 23.1% | 0.542 / 0.618 / 0.505 | 84.1% / 24.0% |
| `research`, point mass from 3 rows | 0.565 / 0.580 / 0.511 | **64.2% / 64.0%** | 0.539 / 0.539 / 0.502 | 63.5% / 51.6% | 0.532 / 0.616 / 0.505 | 89.5% / 29.4% |
| `research`, point mass from 10 rows | 0.555 / 0.577 / 0.511 | 55.7% / 55.5% | 0.535 / 0.538 / 0.504 | 12.1% / 0.2% | 0.565 / 0.620 / 0.505 | 78.0% / 16.6% |

- **The outlier cutoff** hardly matters to any of the measures: between half and double, every classifier AUC moves by 0.011 or less, about the noise between seeds, and the matched shares by 1.2 points or less. It decides how many rows are left out of a density (a quarter of California's rows at 1.5, 1% at 6), which item *Sparse areas* below looks at.
- **The extra spread** is the setting that carries the privacy rule. At two steps California's generated rows sit on training locations more often than fresh rows do (56.1% against 54.2%, and 55.8% against 54.1% on locations of fewer than ten rows), which the rule forbids; at eight steps the pair is easier to tell apart on California and the bikes (0.582 and 0.592, against 0.563 and 0.576). Four steps is the smallest of the three that keeps the rule.
- **Point masses under `research`**: from three rows, California's generated rows sit on training locations far more often than fresh rows (64.2% against 54.2%); that is what a policy allowing statements about three rows would give, and `research` allows five. From ten rows the matched shares fall to those of `standard` and the pair AUC moves by -0.004 to +0.023. The threshold stays the policy's own minimum.
- **No setting is better on all three tables**, so nothing was changed.

### Sparse areas
The outlier cutoff leaves 15% of California's rows out of the densities of their cells (section 4). Whether that empties the sparse parts of the map was measured on seed 0 of each table. In the holdout, the 5% of points whose nearest other point is farthest away mark the sparse tail; for a set of the same size, *share beyond* is the share of its points whose nearest neighbour in the same set is farther than that distance (another real sample, the training rows, shows what chance gives). *Near a sparse point* is the number of points of the set within that distance of a real sparse point, per sparse point. *AUC near* is the classifier AUC on the pair, real sparse points against the synthetic points near them; *AUC tail* the same for the sparse tail of each set.

| table | set | share beyond | near a sparse point | AUC tail | AUC near |
| --- | --- | --- | --- | --- | --- |
| California | holdout / training rows | 5.0% / 5.7% | 0.53 (training) | | |
| | **as adopted (cutoff 3)** | 4.3% | 0.58 | 0.542 | 0.609 |
| | cutoff 6 | 5.5% | 0.55 | 0.565 | 0.577 |
| | no cutoff | 6.0% | 0.57 | 0.544 | 0.543 |
| | two columns (before) | 11.2% | 0.93 | 0.607 | 0.687 |
| crime | holdout / training rows | 5.0% / 4.7% | 1.32 (training) | | |
| | **as adopted** | 4.0% | 1.21 | 0.480 | 0.556 |
| | no cutoff | 5.0% | 1.23 | 0.515 | 0.554 |
| | two columns | 6.4% | 1.54 | 0.542 | 0.524 |
| bikes | holdout / training rows | 4.8% / 5.3% | 0.78 (training) | | |
| | **as adopted** | 12.7% | 0.66 | 0.561 | 0.631 |
| | no cutoff | 15.0% | 0.55 | 0.576 | 0.708 |
| | two columns | 24.1% | 0.37 | 0.757 | 0.880 |

**The sparse areas are not emptied.** As many synthetic points lie near a real sparse point as training points do (0.58 against 0.53 on California, 1.21 against 1.32 on the crime table), and the sparse tail is about as large (4.3% against 5.0% and 5.7%). What the cutoff does on California is pull the points of a sparse cell somewhat toward its core: next to the real sparse points the synthetic ones are told apart at 0.609, against 0.543 with no cutoff (about 120 points each, so a standard error near 0.04). On the crime table it makes no difference, and on the bike table the cutoff does better than none (0.631 against 0.708). Before this change all three tables were worse on every measure here.

**The smallest change that would remove the California effect** is a cutoff of 6 robust standard deviations: 204 of 16,512 rows left out instead of 2,560; share beyond 5.5%, AUC near 0.577. It keeps the privacy argument: with it the isolated-location and matched-location tests pass under every policy, the membership AUC on the three tables is unchanged (0.511, 0.501, 0.508), and the matched shares fall slightly (*How sensitive* above). It is not adopted: the sparse areas are not visibly emptied at 3, the change is within the noise on the other two tables, and a row between three and six robust standard deviations from its cell's core (a farm a few kilometres outside a town) would again pull its cell's density toward it.

### Alternatives measured
On California Housing, seed 0, with the pair replaced outside the engine by the same place (an early prototype: a plain normal density in each cell, cells of at least 10 rows, no core), and then in the engine:

| variant | all columns | pair | on a training location (holdout 54.2%) |
| --- | --- | --- | --- |
| before: two columns | 0.701 | 0.711 | 34.5% |
| place where the heuristic order puts it (last) | 0.760 | 0.538 | 58.6% |
| the same with 1,024 bins per predictor | 0.750 | 0.545 | 58.0% |
| **place first** | 0.609 | 0.555 | 59.8% |
| place first, 1,024 bins | 0.597 | 0.555 | 59.8% |
| place first, covariance widened four times | 0.610 | 0.554 | 53.6% |
| place first, cells of at least 20 rows (the `strict` minimum), widened four times | 0.607 | 0.592 | 48.8% |

In the engine (pair only, same seed): widening the core's covariance by 1, 2 or 4 with no lattice variance gave 55.8%, 54.4% and 53.4% on a training location and a pair AUC of 0.543 to 0.549; a lattice variance of 1, 4, 9 or 16 squared steps with no widening other than the core's own spread gave 52.1% at 16 (pair 0.555); leaving no row out of the cores (no `TRIM_DISTANCE`) raised the pair AUC from 0.542 to 0.567. Each of these numbers moves by about 0.01 between seeds. The bins of a predictor are a parameter of the whole chain and stay at 128: 1,024 gained 0.012 on one seed, within that noise.

**The fabricated coast** (`tests/statistical/test_coordinate_pairs.py`): 20,000 points on land west of a wavy coastline, with a round lake, two towns and the country between them, a region label and a value that falls with the distance from the sea; four decimals. `Profiler(seed=0)`, `generate(20000, seed=1)`.

| | two columns (`coordinates="off"`) | one place |
| --- | --- | --- |
| generated points in the sea or the lake | 1.95% | 0.17% |
| share of each region, error at most | 0.002 | 0.005 |
| correlation of the value with the distance from the sea, error | | under 0.05 |
| fit seconds | 3.1 | 3.9 |

## Consequences
**Behaviour changes** (fit again to get them; stored fingerprints generate as before).
- A table with a detected pair is modelled differently: the two columns have no marginal, the place is the chain copula's first column, and the generated points are drawn in cells. On the nine tables of the public benchmark only California Housing has a pair; the other eight fit exactly as before.
- Fingerprints of tables without a pair are unchanged byte for byte (the golden fingerprint and generation hashes of `tests/statistical/test_golden.py` are identical). The manifest JSON Schema gains `CoordinateSpec` and the optional `model.coordinates`.
- `scenarios.mutate` refuses either column of a pair, `merge` refuses fingerprints with one, the calibrator skips their targets.

**Not done, and open.**
- The place goes first in the chain copula only; the other joint models hold it as one more column (section 3, with a note in the manifest), which a Gaussian copula holds poorly (a curve of cells has no linear relation with anything). Their fidelity with a pair was not measured.
- Detection reads English names only; a pair named in another language, or `x`/`y`, must be declared.
- A row with one half of a pair present makes no pair: there is no model for "the longitude is missing here".
- The temporal pipeline does not model places, and tracks (the same entity moving over time) are not modelled as paths.
- A cell is a rectangle in the source's coordinates; very long thin cells near the poles and pairs that cross the antimeridian (longitudes from 170 to -170) were not looked at.
- The rule that leaves rows out of a cell's core (`TRIM_DISTANCE`, at most `n - cell_min` rows), the lattice variance (four steps) and the point-mass threshold (`POINT_MASS_FACTOR`, the policy minimum) are judgements, set on one seed of California Housing and the fabricated tables above and checked on the other seeds and the two public tables; *How sensitive the three judgements are* shows what half and double of each do.

## Addendum (2026-11-27): a table whose ZIP code lost its place

**The regression.** On the development set, one table with coordinates got worse with this change: a city's code-complaint records (`seattle-code-complaints`; 48,000 training and 12,000 holdout rows; the feature columns are the record type and two finer descriptions of it, the open and last-inspection dates, the inspection result and status, city, state, ZIP code, latitude and longitude). Its feature-column classifier AUC went from 0.573 to 0.632, beyond the development set's noise rule of 0.02, while every single column stayed at 0.53 or below.

**Reproduced, against seed noise.** The development-set harness (`benchmarks/compete/run.py devset run`, split seed 0) with three generate seeds, on the integration branch with the pair modelled (`on`), the same engine with `coordinates="off"` as the default (`off`), and 0.1.0:

| generate seed | 0.1.0 | integration branch, `coordinates="off"` | integration branch, pair modelled |
| --- | --- | --- | --- |
| 1 | 0.573 | 0.573 | 0.632 |
| 2 | 0.571 | 0.573 | 0.630 |
| 3 | 0.576 | 0.581 | 0.635 |
| membership AUC, seeds 1 to 3 | 0.513, 0.506, 0.496 | 0.513, 0.506, 0.496 | 0.498, 0.503, 0.498 |

The effect (+0.059 on average) is twelve times the spread between seeds, and it is the pair's: with `coordinates="off"` the integration branch, which also carries the time-of-day structure of ADR-0018, scores as 0.1.0 did.

**Which dependence was lost.** The classifier AUC on the two coordinates together with one other column, generate seed 1 (the pair alone: 0.556 with the place, 0.589 without):

| column | with the place first | `coordinates="off"` |
| --- | --- | --- |
| ZIP code | **0.667** | 0.592 |
| record type description | 0.571 | 0.586 |
| open date | 0.544 | 0.572 |
| last inspection date | 0.549 | 0.577 |
| each of the other six | 0.551 to 0.556 | 0.586 to 0.591 |

Every column goes better with the location than before except one: the ZIP code. The work budget had no part in it: the chain was not limited (`limited_columns` 0; 55 million passes of a budget of 1,000 million). The cause is how the ZIP code sees the place. Without the pair, the chain generated the ZIP code (30-odd values, an atomic column) before the coordinates, and each coordinate was drawn from leaves of its ZIP code. With the place first, the ZIP code is drawn given the place, and a predictor is seen through 128 equal-probability bins: about 375 rows of neighbouring cells, which on a city's map span several ZIP codes. A ZIP code drawn from such a bin often belongs to the next district.

**The fix: the place is seen at the scale of its cells.** The chain copula gains `column_bins` (`ChainCopula.fit(column_bins={column: bins})`, stored in `params["column_bins"]`): a column can be seen as a predictor through another number of bins than the chain's 128. The profiler gives the place one bin per cell, at least 128 and at most 4,096 (the chain's limit). A tree can then split the place where a district ends, and a ZIP code is drawn from the rows of a cell or two. Nothing else changes: the other columns keep 128 bins, trees still need `leaf_min` rows on either side of a split and in every leaf, and the cost of a split search does not depend on the number of bins (rows are sorted on node and bin). This is general: it applies to any column that depends on the location at a finer scale than 128 runs of the map, and it was not tuned on this table. With the place's bins from the global setting alone, the same table gave 0.585 at 1,024 bins and 0.581 at 4,096.

A rule that ordered the chain differently was tried first and dropped: generating a column that the cells nearly determine (at least 80% of the rows hold their cell's most common value; 86% for the districts below) before the place, with the place drawn given it. On a fabricated table with a hundred rectangular districts it made matters worse (the district agreed with the generated point on 62% of the rows, against 77% with the place first and one bin per cell), because a district is several stretches of the curve of cells and a density over the curve spills between them. With each coordinate its own column (`coordinates="off"`) the same table gives 90%: rectangular districts are the case where conditioning each coordinate on the district is exact. Tiling the points inside each district, so that a cell never straddles two, is the way to close that gap and was not built.

**Results** (feature-column classifier AUC for the development-set tables, all-column for the three tables of *Measurements*; generate seeds 1 to 3, or seeds 0 to 2):

| table | 0.1.0 | integration branch, pair first with 128 bins | with one bin per cell | membership AUC with the fix |
| --- | --- | --- | --- | --- |
| code complaints, seeds 1, 2, 3 | 0.573, 0.571, 0.576 | 0.632, 0.630, 0.635 | **0.577, 0.588, 0.583** | 0.500, 0.505, 0.501 |
| (the same with `coordinates="off"`) | | 0.573, 0.573, 0.581 | | |
| USGS earthquakes 2023, seed 1 | 0.986 | 0.988 | **0.986** (`off`: 0.984) | 0.502 |
| California Housing, seeds 0, 1, 2 | 0.701, 0.720, 0.709 | 0.578, 0.598, 0.579 | **0.578, 0.580, 0.574** | 0.502, 0.508, 0.501 |
| street-level crime, seed 0 | 0.553 | 0.543 | **0.545** | 0.502 |
| dockless bikes, seed 0 | 0.798 | 0.646 | **0.606** | 0.513 |

On the complaints table the fix takes back 0.051 of the 0.059: the mean is 0.583, 0.010 above 0.1.0 (inside the 0.02 rule) and 0.007 above the same engine without the pair, about the spread between seeds. On the bikes the classifier AUC falls a further 0.040; on California it is unchanged within noise (0.577 on average against 0.585). The pair-alone AUCs, the shares of generated rows on a training location and the fit times are unchanged (fit 12.7 to 13.4 s on California, 6.2 s on the crime table). The earthquake table's score is set by its `updated` column (0.92 on its own), which the pair does not touch.


# T19 data provenance

The main experiments use the streams supplied by
[River 0.27.0](https://github.com/online-ml/river/tree/0.27.0/river/datasets).
The [frozen configuration](../protocol_config.json) specifies their lengths,
seeds, order and preprocessing. The [reproduction guide](../REPRODUCE.md)
shows how to rerun both streams with the shared runner.

## Elec2

Elec2 describes the Australian New South Wales electricity market and records
one observation per half-hour period. The benchmark spans May 1996 to December
1998. The experiment uses the [River Elec2 loader](https://github.com/online-ml/river/blob/0.27.0/river/datasets/elec2.py)
and the [`electricity.zip` archive referenced by that loader](https://maxhalford.github.io/files/datasets/electricity.zip).
The unpacked `electricity.csv` used for verification had SHA-256
`c10a416790ef8ab96089e5adfd2febb7c9cec72bd80dfecb2342f2283b86b88a`.
See [Harries's dataset report](https://citeseerx.ist.psu.edu/document?doi=31c493f93edf4a2440add1db8797cbd1143612b8&repid=rep1&type=pdf)
and [Gama et al.'s description of the benchmark](https://sweet.ua.pt/gladys/Papers/GamaMedasCastilloRodriguesSBIA04.pdf).

T19 uses the first 10,000 rows in file order, matching the original UnimNeuron
complete-run length for Elec2. The encoded `date` in this prefix ranges from
`0` to `0.030707`. Calendar timestamps for the prefix are unavailable in the
River CSV. The model sees `date`, integer weekday code `day`, and within-day
period code `period`. It also sees `nswprice`, `nswdemand`, `vicprice`,
`vicdemand`, and `transfer`. The CSV supplies normalized values for the price,
demand and transfer features. River maps `UP` to `True` and `DOWN` to `False`.
The checked prefix has both labels and no blank or `?` fields. T19 applies no
imputation. This single prefix provides evidence for the observed stream.

## Agrawal with concept drift

Each observation is one synthetic record from the
[River Agrawal generator](https://github.com/online-ml/river/blob/0.27.0/river/datasets/synth/agrawal.py).
The six numeric fields are `salary`, `commission`, `age`, `hvalue`, `hyears`,
and `loan`. The three categorical fields, `elevel`, `car`, and `zipcode`, enter
the model as their numeric codes. The generator produces the binary label.

Each 20,000-observation stream uses River's `ConceptDriftStream` with
classification function 0 before the change and function 2 after it, transition
position 2,500 and width 1,000. The five main seeds are 7, 17, 27, 37 and 47.
The run seed controls the first generator and the transition mix, and the run
seed plus 1,000 controls the second generator. The pilot uses seed 0. The
generators use `balance_classes=False` and `perturbation=0.0`.

## Shared preprocessing

Both streams preserve source feature order and map binary labels to integers
0 and 1. The first 200 observations initialise the model and fit the feature
min-max scaler. A feature with zero warm-up range uses a range of 1. In the
scored period, the frozen scaler clips transformed values to `[0, 1]`, then
the model predicts each observation before learning from its label.

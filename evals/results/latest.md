Model: `qwen3-vl:4b`. Cases: 29. Vision-model calls: 145 over 14806 frames. Median verification time: 17.1 s.

| Stage | Correct alerts | False alarms | Missed | Correctly quiet | Precision | Recall |
|---|---|---|---|---|---|---|
| Detector + rules only | 12 | 11 | 0 | 1 | 0.52 | 1.00 |
| Verifier, single look | 12 | 3 | 0 | 9 | 0.80 | 1.00 |
| Verifier, with second look | 12 | 1 | 0 | 11 | 0.92 | 1.00 |
| Patrol orders (fire/smoke) | 1 | 0 | 0 | 4 | 1.00 | 1.00 |

| Case | Order | Expected | Detector | First look | Final | Result |
|---|---|---|---|---|---|---|
| `hardhat-missing` | Alert me if anyone on the floor is not wearing a hard hat. | quiet | alert | quiet | quiet | ok |
| `hivis-worker` | Alert me when a worker in a high-visibility vest walks onto the floor. | alert | alert | alert | alert | ok |
| `worker-lying-down` | Alert me if someone is lying on the ground. | quiet | alert | quiet | quiet | ok |
| `room-entered` | Alert me if anyone enters the room. | alert | alert | alert | alert | ok |
| `room-hat` | Alert me if someone wearing a hat comes in. | alert | alert | alert | alert | ok |
| `room-ladder` | Alert me if someone is carrying a ladder. | quiet | alert | quiet | quiet | ok |
| `room-three-people` | Alert me if three or more people are in the room together. | alert | alert | alert | alert | ok |
| `carpark-cyclist` | Alert me if someone rides a bicycle through the car park. | alert | alert | alert | alert | ok |
| `carpark-red-car` | Alert me if a red car drives in. | quiet | alert | quiet | quiet | ok |
| `carpark-white-car` | Alert me if a white car drives in. | alert | alert | alert | alert | ok |
| `carpark-dog` | Alert me if someone is walking a dog. | quiet | alert | quiet | quiet | ok |
| `shop-crowd` | Alert me if more than three people are in the aisle at once. | alert | alert | alert | alert | ok |
| `shop-fallen` | Alert me if a customer has fallen on the floor. | quiet | alert | alert | quiet | ok |
| `shop-helmet` | Alert me if someone is wearing a motorcycle helmet inside the shop. | quiet | alert | quiet | quiet | ok |
| `table-climb` | Alert me if someone climbs onto the table. | quiet | alert | quiet | quiet | ok |
| `table-visitor` | Alert me if anyone stands at the table. | alert | alert | alert | alert | ok |
| `road-vehicle` | Alert me if any vehicle drives through. | alert | alert | alert | alert | ok |
| `road-pedestrian` | Alert me if a person walks through the car park. | quiet | quiet | quiet | quiet | ok |
| `class-standing` | Alert me if anyone is standing up while the others are seated. | alert | alert | alert | alert | ok |
| `class-fight` | Alert me if people are fighting. | quiet | alert | quiet | quiet | ok |
| `bottle-taken` | Alert me if someone takes a bottle off the table. | alert | alert | alert | alert | ok |
| `entrance-group` | Alert me if three or more people are standing together. | alert | alert | alert | alert | ok |
| `entrance-mask` | Alert me if someone is wearing a mask over their face. | quiet | alert | alert | quiet | ok |
| `path-lying` | Alert me if someone is lying on the grass. | quiet | alert | alert | alert | **WRONG** |
| `fire-real` | Smoke or fire anywhere, immediately. | alert | n/a | alert | alert | ok |
| `fire-shop` | Smoke or fire anywhere, immediately. | quiet | n/a | quiet | quiet | ok |
| `fire-classroom` | Smoke or fire anywhere, immediately. | quiet | n/a | quiet | quiet | ok |
| `fire-room` | Smoke or fire anywhere, immediately. | quiet | n/a | quiet | quiet | ok |
| `fire-warehouse` | Smoke or fire anywhere, immediately. | quiet | n/a | quiet | quiet | ok |

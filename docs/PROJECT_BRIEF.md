# Project brief

**CathodeScreen: screen cathode materials by voltage, stability, and uncertainty.**

This page says what the project is for, what it promises and what it leaves out. Results are in the
[README](../README.md) and the [shortlist](SHORTLIST.md), and test numbers in the
[model card](MODEL_CARD.md).

## The question

Open databases describe hundreds of thousands of materials, but a practical question is still hard to
answer:

> Which cathode materials have a high voltage and a large capacity, are stable enough, avoid the elements
> I don't want, and have predictions I can trust?

CathodeScreen treats this as a trade-off between several goals. It does not hide them in one score.

## Who it is for

- **Materials researchers** who want a short list to calculate or test next.
- **Students and teachers** who want to see how composition, voltage and stability are linked.
- **Machine learning practitioners** who want an example of careful testing on scientific data.

**Non-commercial only.** The data and the trained models include GNoME (CC BY-NC 4.0).

## Scope of version 1

| Included | Left out |
|---|---|
| Lithium and sodium cathodes | Other ions, anodes, solid electrolytes |
| Average voltage, capacity, energy, stability, volume change where known | Cycle life, charging speed, safety, conductivity |
| Known electrodes and candidates from open databases | Proof that a candidate can be made |
| An error range for every predicted voltage | A single "best material" |
| The source, licence and version of every entry | Commercial use |

It does not replace quantum calculations (DFT), experiments or cell tests.

## Data

| Source | Used for |
|---|---|
| Materials Project, insertion electrodes | Voltage, capacity and volume change of known electrodes |
| Materials Project, material summaries | Structures, energies and stability |
| GNoME, inside Materials Project | More candidates, and training data for the graph network |
| JARVIS-DFT | A test against a second database |

The [data card](DATA_CARD.md) lists versions, licences and known problems.

## How it fits together

```mermaid
flowchart TD
    A[Open databases] --> B[Clean, check and group related materials]
    B --> C[Two voltage models]
    C --> D[Average with an error range]
    D --> E[Tests on unseen material families]
    E --> F[Filter and compare trade-offs]
    F --> G[Web explorer, API, command line]
    F --> H[Second opinion from two atomistic models]
    H --> I[Check published experiments]
    I --> J[Lithium and sodium shortlists]
```

## Rules the project follows

1. **No leaked answers.** Versions of the same material never appear in both training and test data. The
   graph network is not pretrained on any material that shares a framework with a known electrode.
2. **Decide on one split, confirm on another.** Design choices use the first. The second only checks them.
3. **A complex model has to earn its place.** The graph network stays because averaging it with the simpler
   model lowers the error on the same materials.
4. **Say how sure you are.** Ranges are tested, and unfamiliar chemistry is marked.
5. **Compare with reality.** Known cathodes have to come out sensibly, and predictions are set against
   published measurements.
6. **Everything can be traced and rebuilt.** Downloads are pinned by version and hash.

## Did version 1 meet its goals?

| Goal | Result |
|---|---|
| Voltage error near or below 0.25 V on unseen families | Close: 0.254 V and 0.258 V on two splits |
| 90% ranges hold the reference value about 90% of the time | Met: 89.7% and 89.5% |
| Known cathodes behave sensibly | Met: the DFT voltage is inside the range for 9 of 9 |
| Tested against a second database | Partly: stability and electronic properties only, because JARVIS has no voltages |
| A shortlist with evidence for each material | Met: 7 lithium and 5 sodium candidates |
| Confirmed by new DFT or experiment | Not done |

## Main risks

| Risk | What is done about it |
|---|---|
| DFT differs from experiment | Results are called leads, and the gap to measured values is shown |
| Candidates differ from the electrodes the models learned from | Unfamiliar chemistry is marked, and a second opinion is required for the shortlist |
| GNoME materials look more stable than they are | They are labelled and can be switched off |
| A candidate may be impossible to make | The shortlist says which ones have been made before |
| Band gap is mistaken for conductivity | It is described as a rough electronic hint only |

## What comes next

- Read the full papers behind the top candidates, not only the abstracts.
- Have the shortlist checked with new DFT calculations or in a lab. Groups that can do either are welcome
  to use it, with credit.
- Later: more ions, structure file upload, and filters for cost and element abundance.

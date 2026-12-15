# TDOST — Textual Descriptions Of Sensor Triggers

Official code release for:

> **Layout-Agnostic Human Activity Recognition in Smart Homes through Textual
> Descriptions Of Sensor Triggers (TDOST).**
> Megha Thukral\*, Sourish Gunesh Dhekane\*, Shruthi K. Hiremath, Harish
> Haresamudram, Thomas Ploetz. *Proc. ACM Interact. Mob. Wearable Ubiquitous
> Technol.* 9(1), Article 19, March 2025.
> [\[paper\]](https://doi.org/10.1145/3712278)
>


Activity recognition in smart homes is usually tied to one home's particular
sensor layout: a model learned in one house encodes *which* sensor fired, so it
does not carry over to a house whose sensors sit elsewhere. TDOST removes that
dependence by describing each sensor trigger **in natural language** and
learning over sentence embeddings instead of raw sensor identities. Because the
representation is textual, a classifier trained in one home transfers to another
without re-engineering per-home features.

The pipeline has four stages:

1. **Label merging** — each house's activity vocabulary is mapped into a shared
   label space, so houses with different activity sets become comparable.
2. **Sentence generation** — every sensor trigger becomes a sentence. Four
   variants are published; see the table below.
3. **Sentence encoding** — sentences are embedded with a frozen pretrained
   sentence encoder (`all-distilroberta-v1`, `sentence-t5-base` or
   `all-MiniLM-L6-v2`).
4. **Activity recognition** — a BiLSTM or ConvLSTM classifier is trained over
   the embedding sequences, either within a house or transferred across houses.

### The four TDOST variants

The code names and the names used in the paper line up as follows. The
difference is whether the sentence carries **temporal** information, and
whether the sentence template is hand-written or LLM-generated.

| `--embedding_type` | paper name | what each sentence contains |
|---|---|---|
| `tdost_basic` | TDOST basic | sensor description + sensor value |
| `tdost_temporal` | TDOST temporal | sensor + value + time. The first trigger in a window carries an absolute time (`"at <h> hours <m> minutes AM"`); every later trigger carries the gap since the previous one (`"After <n> seconds, ..."`) |
| `tdost_llm` | TDOST LLM | LLM-generated sentence for the trigger, no time |
| `tdost_llm_temporal` | TDOST LLM temporal | LLM-generated sentence plus the same time scheme as `tdost_temporal` |

---

## What this repository contains

```
scripts/             numbered end-to-end pipeline (start here)
cfg/                 tuned hyperparameters for every reported cell
data_preprocess/     label merging into the shared activity space
sentence_generation/   TDOST sentence generation and encoding
  gpt/               the LLM-generated sentence variant
generate_folds/      train / val / test fold construction
in_domain_har/       within-house activity recognition
layout_agnostic_har/   cross-house transfer
```


## Setup

```bash
git clone https://github.com/meghathukral/LayoutAgnosticHAR_TDOST.git
cd LayoutAgnosticHAR_TDOST
conda env create -f environment.yml
conda activate <env-name-from-environment.yml>
```

Every script resolves paths **relative to the repository root**, so run them
from there. The layout they expect is:

```
./dataset/<house>/                  raw CASAS event logs
./npy/pre-segmented/                per-activity arrays and sentence embeddings
./folds/pre-segmented/              train / val / test folds
```

For the LLM-generated sentence variant under `sentence_generation/gpt/`, credentials come
from the environment — never hard-code them:

```bash
export AZURE_OPENAI_ENDPOINT="https://<your-resource>.openai.azure.com/"
export AZURE_OPENAI_API_KEY="<your-key>"
```

---

## Data

Download **Aruba, Milan, Cairo and Kyoto7** from the CASAS archive at
<https://casas.wsu.edu/datasets/> and place each house's raw files under
`./dataset/<house>/`.

The very first step — turning raw CASAS event logs into per-activity arrays —
follows **DeepCASAS**, and take that script  `data.py` from
<https://github.com/danielelic/deep-casas> and adapt it to emit, under
`./npy/pre-segmented/`, the four arrays the rest of the pipeline consumes:

| file | consumed by | holds |
|---|---|---|
| `<house>-y.npy` | stage 1, `merge_classes.py` | the raw activity label per window |
| `<house>-x_sensor.npy` | stage 2 | the sensor id that fired, per trigger |
| `<house>-x_value.npy` | stage 2 | that sensor's reading |
| `<house>-x_time.npy` | stage 2 (temporal variants) | the trigger timestamp |

Stage 1 turns `-y.npy` into `<house>-global_labels.npy`, which stage 2 also
reads. Note that upstream DeepCASAS emits a single packed `-x.npy`; the three
`-x_*` arrays are the split form this code expects, so that is the one piece of
glue you have to supply. Everything after that point is in this repository.

```bash
bash scripts/00_download_data.sh     # prints the above and checks what landed
```

---

## Quickstart

The headline setting is cross-house transfer. Aruba → Milan, end to end:

```bash
bash scripts/quickstart.sh                      # aruba -> milan, TDOST temporal, fold 1
bash scripts/quickstart.sh aruba cairo tdost_basic 2   # any other pair / variant / fold
```

Each stage is also available on its own:

```bash
bash scripts/01_preprocess.sh        aruba milan
bash scripts/02_generate_tdost.sh    tdost_temporal all-distilroberta-v1 aruba milan
bash scripts/03_prepare_folds.sh     tdost_temporal all-distilroberta-v1 aruba milan
bash scripts/04_har.sh               aruba tdost_temporal all-distilroberta-v1 bilstm 1
bash scripts/05_layout_agnostic_har.sh aruba milan tdost_temporal naive 1
```

Both methods train on the **source** house and evaluate on the **target**
house; the target is never trained on. What differs is the sentence encoder:

- `--method naive` keeps the sentence encoder **frozen**. Training reads the
  precomputed embeddings from stage 2 and fits a BiLSTM/ConvLSTM over them.
- `--method finetuning` **trains the sentence encoder itself** instead of using
  frozen embeddings. It loads raw sentences, tokenises them on the fly, and
  fine-tunes `sentence-transformers/<encoder>` end to end, mean-pooling the
  token outputs into a single linear classifier. There is no recurrent layer
  on this path.

So the comparison is whether an off-the-shelf frozen sentence encoder suffices,
or whether it has to be adapted to sensor-trigger text.

---

## Hyperparameters

The values selected on the validation split and used for the paper's numbers
live in [`cfg/hyperparameters.yaml`](cfg/hyperparameters.yaml), covering the
within-house, cross-house and few-shot settings for every embedding variant,
house, sentence encoder and classifier. **The experiment code reads this file
directly**, so reproduction does not require re-running any search, and you do
not pass learning rates on the command line.

To inspect a cell:

```bash
python scripts/_lookup_hp.py layout_agnostic_har naive tdost_temporal aruba all-distilroberta-v1 bilstm lr
# 0.001
```

For example, Aruba → Milan (`naive`, `tdost_temporal`, `all-distilroberta-v1`, BiLSTM)
uses lr = 1e-3, wd = 0.0, batch size 64, 75 epochs.

---

## License

MIT — see [LICENSE](LICENSE). Third-party attributions and the list of code
deliberately **not** redistributed are in [NOTICE](NOTICE).

## Citation

```bibtex
@article{thukral2025tdost,
  author    = {Thukral, Megha and Dhekane, Sourish Gunesh and Hiremath, Shruthi K.
               and Haresamudram, Harish and Ploetz, Thomas},
  title     = {Layout-Agnostic Human Activity Recognition in Smart Homes through
               Textual Descriptions Of Sensor Triggers (TDOST)},
  journal   = {Proceedings of the ACM on Interactive, Mobile, Wearable and
               Ubiquitous Technologies},
  volume    = {9},
  number    = {1},
  articleno = {19},
  numpages  = {38},
  month     = mar,
  year      = {2025},
  doi       = {10.1145/3712278}
}
```

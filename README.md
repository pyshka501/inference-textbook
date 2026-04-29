# Effektivnyj Inferens LLM

> **Ot kvantizacii do peredovykh yader**  
> Pervoe izdanie | Moskva, 2026

[![License: CC0-1.0](https://img.shields.io/badge/License-CC0_1.0-lightgrey.svg)](http://creativecommons.org/publicdomain/zero/1.0/)

## O knige

Eta kniga — nepreryvnyj most mezhdu teoriej vychislenij na GPU i sovremennoj praktikoj production-inferensa LLM. Chitatel' uznayet:

- kak rabotayut GPU i pochemu roofline-model' — glavnyj instrument analiza;
- kak kvantizirovat' modeli (W4/W8/FP8/MXFP4) bez poteri kachestva;
- kak ustroeny vnutri vLLM, SGLang, TensorRT-LLM — KV-kesh, batching, speculative decoding;
- kak pisat' sobstvennye yadra na CUDA/Triton/CUTLASS i integrat' ikh v production.

**Predpolagayemyye znaniya:** arkhitektura transformera na urovne "znayu chto eto takoe", Python.
Vsyo ostal'noye stroitsya s nulya v prilozhenii.

## Struktura

```
CHAST' 0 — Fundament: zhelezo, arifmetika, profilirovaniye
  Gl. 1   Vvedeniye v inferens LLM
  Gl. 2   GPU kak vychislitel'naya mashina
  Gl. 3   Chislovye formaty i arifmetika
  Gl. 4   Profilirovaniye i izmerenie

CHAST' I — Kvantizaciya
  Gl. 5   Osnovy kvantizacii
  Gl. 6   Weight-only kvantizaciya (GPTQ, AWQ, QuIP#, AQLM)
  Gl. 7   Weight+Activation (SmoothQuant, FP8, MXFP4)
  Gl. 8   Kvantizaciya KV-kesh
  Gl. 9   Kvantizaciya dlya reasoning i MoE

CHAST' II — Inferens-servery i sistemnyye tryuki
  Gl. 10  Arkhitektura inferens-servera
  Gl. 11  KV-kesh kak central'naya struktura dannykh
  Gl. 12  Prefix sharing i radix-tree
  Gl. 13  Speculative decoding
  Gl. 14  Sampling i constrained decoding
  Gl. 15  Parallelizm na inferense
  Gl. 16  Disaggregirovannyj i geterogennyj inferens

CHAST' III — Yadra
  Gl. 17  Ierarkhiya instrumentov
  Gl. 18  CUDA C++ i model' ispolneniya (glubokoye pogruzhenie)
  Gl. 19  CUTLASS i CuTe
  Gl. 20  Triton detalizirovanno
  Gl. 21  TileLang, ThunderKittens i al'ternativnyye DSL
  Gl. 22  Yadra dlya attention (FlashAttention, MLA, sparse)
  Gl. 23  Yadra dlya GEMM i kvantovannogo GEMM
  Gl. 24  Yadra kommunikacij i overlap
  Gl. 25  Yadra dlya posobrabotki i semplirovaniya
  Gl. 26  Yadra dlya MoE
  Gl. 27  Profilirovaniye i otladka yader
  Gl. 28  Avtotyuning, avtogeneraciya i ML-dlya-yader
  Gl. 29  Kross-platformennost' i ne-NVIDIA
  Gl. 30  Ot yadra k production
  Gl. 31  Proyektirovaniye novykh yader: metodologiya
  Gl. 32  Otkrytyye problemy i frontir

PRILOZHENIYA
  A   Vvedeniye v transformery
  B   Neobkhodimaya matematika
  C   Ierarkhiya pamyati: spravochnye tablicy
  D   Spravochnik PTX/SASS
  E   Taksonomiya otkrytykh yader
```

## Sboyrka

```bash
git clone https://github.com/pyshka501/inference-textbook
cd inference-textbook
# trebuetsya LaTeX s russkim yazykom (texlive-full ili analogichnyj)
pdflatex main.tex
makeindex main
pdflatex main.tex
pdflatex main.tex
```

Ili ispol'zuyte [Overleaf](https://overleaf.com): zagruzite vsye fajly i skompiliruyte.

## Notebuki

Kazhduyu glavu soprovozhdayet Jupyter-notebook s rabotayushchimi primerami.  
Vse notebuki rabotayut v [Google Colab](https://colab.research.google.com/) i ne trebuyut special'nogo oborudovaniya.

| Glava | Notebook |
|-------|----------|
| 4 | `notebooks/ch04_profiling.ipynb` |
| 6 | `notebooks/ch06_gptq.ipynb` |
| 7 | `notebooks/ch07_smoothquant.ipynb` |
| 13 | `notebooks/ch13_speculative.ipynb` |
| 20 | `notebooks/ch20_triton.ipynb` |
| 22 | `notebooks/ch22_flashattention.ipynb` |
| 23 | `notebooks/ch23_gemm.ipynb` |
| 28 | `notebooks/ch28_autotune.ipynb` |

## Licenziya

Tekst knigi: [Creative Commons Zero 1.0 Universal](LICENSE).  
Kod: [MIT License](LICENSE-CODE).

## Kontribuciya

Pull requests privetstvuyutsya.  
Sm. [CONTRIBUTING.md](CONTRIBUTING.md) dlya rukovodstva.

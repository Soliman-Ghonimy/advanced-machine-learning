# Data

`concrete.csv`: Concrete Compressive Strength, I-Cheng Yeh (1998), UCI Machine Learning Repository,
[doi 10.24432/C5PK67](https://doi.org/10.24432/C5PK67), licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: converted from Excel to CSV and the columns
renamed; no value was changed. Columns: cement, slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate (kg/m3),
age (days), compressive strength (MPa).

Reference: I-C. Yeh, Modeling of strength of high-performance concrete using artificial neural networks, *Cement and
Concrete Research* 28(12), 1797-1808, 1998.

`crack_sample.zip`, `crack_copies.jpg`: from *Concrete Crack Images for Classification*, Çağlar Fırat Özgenel (2019), Mendeley Data, version 2,
[doi 10.17632/5y9wdsg2zt.2](https://doi.org/10.17632/5y9wdsg2zt.2), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes: 400 pictures (200 of each class, no copies) made smaller to 112 x 112 pixels; eight pictures joined in one file.

`co2_mm_mlo.csv`: monthly mean CO2 at Mauna Loa, NOAA Global Monitoring Laboratory (gml.noaa.gov/ccgg/trends) and Scripps Institution of
Oceanography, file of 16 December 2026, unchanged. The header of the file names the conditions of use.
The values before May 1974 come from Scripps, whose data are under CC BY 4.0 (scrippsco2.ucsd.edu).

`nile.csv`: yearly flow of the Nile at Aswan, 1871 to 1970, in 10^8 cubic metres; G. W. Cobb, The problem of the Nile, *Biometrika* 65(2),
243-251, 1978; taken from the Python package statsmodels, where it is marked as public domain.

`vitruvius_books.txt`: the ten books of *The Ten Books on Architecture* by Vitruvius, translated by Morris Hicky Morgan (Harvard University
Press, 1914), public domain in the USA, made from the text of Project Gutenberg (eBook 20239) with `code/ch18_text.py`: without licence text,
preface, contents, notes, captions and index; accents removed. This is not a Project Gutenberg edition.

`words_small.npz`: 10,000 frequent words and the words of Chapter 18 from the GloVe vectors "Wikipedia 2014 + Gigaword 5", 50 numbers for each
word (nlp.stanford.edu/projects/glove), Public Domain Dedication and License 1.0; stored with half precision.

`gpt_vitruvius.pt`: weights of the small GPT of Section 18.6, first of three runs, half precision; trained with `code/ch18_gpt.py`.

`contract.txt`, `contract_questions.txt`, `contract_absent.txt`: a contract with 45 clauses, 50 questions with the number of the right clause,
and 14 questions that it does not answer; written for Chapter 24. Not a legal text. Free to use under the licence of this repository.

`contract_vectors.npz`: the words of these three files from the GloVe vectors "Wikipedia 2014 + Gigaword 5", 300 numbers for each word
(nlp.stanford.edu/projects/glove), Public Domain Dedication and License 1.0; stored with half precision.

`net3.npz`: the water network Net3, one of the examples of EPANET (United States Environmental Protection Agency, public domain), read with the
Python package WNTR (github.com/USEPA/WNTR). It holds the largest part that is connected by pipes: 94 junctions with positions (`P`), 115 pipes
(`E`) with their strength (`c`, the flow for a loss of one metre), and the heads in metres at every hour (`H`, `t`), computed by EPANET.

`water_fill0.pt`: the network of Section 23.7, trained by `code/ch23_water.py` on 3,000 invented towns (26,257 weights, made for this book).

`crack_unet.pt`: the U-Net of Section 16.6, trained by `code/ch16_segment.py` on painted cracks (271,909 weights, half precision).

`clothes_sentences.pt`: decoder, reader of sentences and noise network of Section 19.8, trained by `code/ch19_steer.py` on Fashion-MNIST
(Xiao, Rasul and Vollgraf, 2017, MIT licence); half precision. Both files were made for this book.

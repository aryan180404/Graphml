# Elliptic's notice about future information

**Source:** the "Known issues" section, marked as updated on 9 December 2026, of https://www.kaggle.com/datasets/ellipticco/elliptic-data-set. Read directly in a browser on 24 December 2026. This is a summary in our words. Check the page itself before relying on it.

| Columns | Content | Problem |
|---|---|---|
| f23 to f94 (72 columns) | history of the addresses a transaction spends from and pays to | computed over each address's history up to 2019, although the transactions run from about January 2016 to October 2017 |
| f95 to f130 (36 columns) | summary of parent transactions, which came earlier | not flagged |
| f131 to f166 (36 columns) | summary of child transactions, which spend the money later | describes what happened afterwards |

Elliptic also says that its 2019 paper is affected, that scores from all 166 features are an upper bound, and that reports should name the features used and keep the split by time. It points to Šafář et al. 2026, "The enemy of reproducibility is opacity".

## How we mapped the names to positions

Elliptic counts 166 features and says that the first 94 include the time step. The file has 167 columns: the transaction id, the time step and 165 others. So we take f1 to be the time step, and f*k* sits at position *k* − 2 among our 165 columns, counting from zero. The flagged positions are 21 to 92 and 129 to 164. The group sizes (72, 36 and 36) fit this reading. It is still our reading, because the raw file has no column names.

## What the notice does not settle

- Whether f95 to f130 inherit the address-history problem from the parent transactions.
- How the columns were standardised. Šafář et al. report that the whole data set was used, test period included. We have not read their full paper.

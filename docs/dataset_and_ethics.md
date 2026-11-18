# Dataset and ethics

## Source and citation
Ho, M. Y., Pham, H. M., Saeed, A., & Ma, D. (2025). WF-PPG: A wrist-finger dual-channel dataset for studying the impact of contact pressure on PPG morphology. *Scientific Data*, 12, 200. https://doi.org/10.1038/s41597-025-04453-7

Data: Figshare, https://doi.org/10.6084/m9.figshare.27011998 — file `WF-PPG (3rd).zip`, 384 MB, MD5 `b3b9fa42d2f8429cf7ed3c4dcdcdaa75`.

## Licence and access
The Figshare record states **CC BY 4.0**. Download the data from Figshare; no credentials are needed by this project's code beyond that public download.

## Why raw data are not in this repository
The authors' record is the authoritative copy, it is large, and copying it would add nothing. This repository holds only derived per-window features, result tables and model predictions, attributed to the dataset. Participant labels are the dataset's own anonymous numbers. The demographics file is not redistributed.

## Ethics
This project is a secondary analysis of a public, de-identified dataset and collected no data. Ethics approval and consent for the original recordings are described by the dataset authors in their paper.

## What the pressure signal represents
A load cell between the wrist PPG module and a movable clamp jaw. Units are uncalibrated and the scale differs between sessions. It approximates how hard the sensor is pressed; it is not a direct skin-interface pressure, not arterial pressure and not earlobe-cuff pressure.

## Population limits
27 young, healthy, mostly sedentary adults, one device, seated recordings. Results should not be transferred to older people, patients, other skin or vascular conditions, other body sites or moving users.

## Protocol note
The paper describes wrist clamp pressure increasing across sessions. In the distributed files, mean pressure does not rise consistently with the session number (median participant Spearman correlation 0.20; negative in 37% of participants). We could not explain this from the files, so "session order" effects here should be read with caution.

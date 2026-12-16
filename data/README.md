
# Dataset Instructions

## Dataset Name
Credit Card Fraud Detection

## Source
[Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## Download Instructions

1. Open the Kaggle dataset link.
2. Download the dataset.
3. Extract the downloaded ZIP file.
4. Copy `creditcard.csv` into this folder.

## Expected File Location

```text
Real-Time-Fraud-Detection/
└── data/
    ├── README.md
    └── creditcard.csv
```

**Note:** The original CSV file is excluded from GitHub because it is approximately 150 MB. Download it separately before running the analysis scripts.

## Verified build used for the Review 3 simulator

For the packaged simulator build, the same public dataset file was fetched from this Hugging Face mirror because Kaggle's download endpoint required authentication in the build environment: [creditcard.csv](https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection/resolve/main/creditcard.csv). The downloaded file was 150,828,752 bytes and matched the mirror page's published SHA-256: `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. The raw data is not part of the delivered bundle; the trained model and reproducible evaluation outputs are included there.


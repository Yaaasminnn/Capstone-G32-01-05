# Prototype 
## Requirements
- [Git](https://git-scm.com/install/) (for downloading the repo, **not required**)
- [Python](https://www.python.org/downloads/)
- [Pip](https://pip.pypa.io/en/stable/installation/)

## How to Run
1. Download or clone the repo
```bash
git clone https://github.com/Yaaasminnn/Capstone-G32-01-05.git@latest
```
2. Open `proof_of_concept/src/index.html` in the browser of your choice to run the site

## Training the Model
3. Update the working directory
```bash
cd proof_of_concept/src
```
4. Install requirements 
```bash
pip install -r requirements.txt
```
OR
```bash
python -m pip install -r requirements.txt
```
5. Add the Pecan Street Data
download the 15 minute interval data for california, austin and new york from [pecan street](https://dataport.pecanstreet.org/academic)
extract the files to the current directory
```
proof_of_concept/src/
├── aggregate_data.py
├── 15minute_data_austin.csv
├── 15minute_data_california.csv
└── 15minute_data_newyork.csv
```
5. Train the model and display preliminary results
```bash
python train.py
```

## Configuring the training model
The config.json file has all the parameters used to train the model. these values can be edited to change the training.

### test_percentage
the dataset is divided into training and testing. this value is the percentage of data used for testing.

eg: test_percentage = 0.2 -> 20% of the dataset is for testing and 80% for training
### validation_percentage
after splitting the testing and training data, we split off another section from training for validation. this value is the percentage of **training** data used for validation

eg: validation_percentage = 0.2
```
dataset
├──20% testing
├──80% training data.
  └── 16% validation
  └── 64% training
```
### epochs
This is the number of times the model trains over the dataset
### step_size
Every epoch we adjust the weights of the data a little bit. this is the amount we change them by.
### patience
If we train the data forever, it will eventually memorize the training data and perform worse at new data (overfitting). this value prevents overfitting by cutting the training short if it stagnates for X epochs



# Transformer Sizing – Proof of Concept 
## Requirements
- [Git](https://git-scm.com/install/) (for downloading the repo, **not required**)
- [Python](https://www.python.org/downloads/)
- [Pip](https://pip.pypa.io/en/stable/installation/)

## How to Run
1. Download or clone the repo
```bash
git clone https://github.com/Yaaasminnn/Capstone-G32-01-05.git@latest
```
2. Open `proof_of_concept/src/website/index.html` in the browser of your choice to run the site
**OR** run the following command in same location as `index.html` and visit http://localhost:8000:
```bash
python -m http.server 8000
```

## Training the Model
3. Update the working directory
```bash
cd proof_of_concept/src/website
```
4. Install requirements 
```bash
pip install -r requirements.txt
```
OR
```bash
python -m pip install -r requirements.txt
```
5. Train the model
```bash
python train_model.py
```

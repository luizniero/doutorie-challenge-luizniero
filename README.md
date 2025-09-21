# doutorie-challenge
ia challenge of doutorie

Candidate: Luiz Niero (https://www.linkedin.com/in/luiz-niero-msc/)

### About decisions

1. I used a statistic based modell called 'IsolationForest' Its fast and doest not require too many data
2. I chose not to work with missing data, due to the rule of not using data where there is no information about errors
3. I also analised the attributes using a data analysis technique called 'parallel coordinates'. The image are in 'plots_raw' and 'parcoords_pairs_raw' directories



### How to use
1.If you want to train the statistic model with a new corpus, you need to run

`python analisa_prepara_dados.py`

the .pkl files that are used for prediction will be created.

2. To make a prediction, change the csv name in `faz_predicao.py` and then run

`python faz_predica.py`


### Another infos
There is also data that is rejected (in addition to the set with the failures). I don't know if they were placed proportionally, but I decided not to process them (for example, coolant temperature < 0). The reason I didn't process the data was the lack of time to solve the challenge.


### Time spend
8 hours


### Tools used
- OpenAi chatGpt
- Google Ai Studio


### What I would do if I had more time:

1. I would train other identification models.
2. I would take better care of the outputs (I would create more elaborate outputs that make more sense to a mechanic).
3. I would process the data (I would remove impossible information like negative liquid temperature (we are in Brazil).
4. I would create an API that receives the file and returns the message.


Thank you

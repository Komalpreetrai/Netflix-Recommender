#  Problem Description 
# Netflix is all about connecting people to the movies they love. To help customers find those movies, they developed world-class movie recommendation system: CinematchSM. Its job is to predict whether someone will enjoy a movie based on how much they liked or disliked other movies. Netflix use those predictions to make personal movie recommendations based on each customer’s unique tastes. And while Cinematch is doing pretty well, it can always be made better.
# Now there are a lot of interesting alternative approaches to how Cinematch works that netflix haven’t tried. Some are described in the literature, some aren’t. We’re curious whether any of these can beat Cinematch by making better predictions. Because, frankly, if there is a much better approach it could make a big difference to our customers and our business.
# Problem Statement
# Netflix provided a lot of anonymous rating data, and a prediction accuracy bar that is 10% better than what Cinematch can do on the same training data set. (Accuracy is a measurement of how closely predicted ratings of movies match subsequent actual ratings.) -->

import numpy as np
import pandas as pd
import os
from flask import Flask, render_template,request

netflix_overall_data=pd.read_csv(r"C:\Users\komal\Downloads\netflix_india_shows_and_movies.csv")
netflix_data=pd.read_csv(r"C:\Users\komal\Downloads\netflix_india_shows_and_movies.csv")

column_del=['hook_text','release_date','mood_tag','creator','audio','subtitles','tags','similar_titles_id']
netflix_data = netflix_data.drop(columns=column_del,errors='ignore')
netflix_overall_data=netflix_overall_data.drop(columns=column_del,errors='ignore')

netflix_data = netflix_data.rename(columns={"genre": "listed_in"})
netflix_overall_data = netflix_overall_data.rename(columns={"genre": "listed_in"})


netflix_data=netflix_data.fillna('')
netflix_overall_data=netflix_overall_data.fillna('')
netflix_data.isnull().sum()

def clean_data(x):
    return str.lower(x.replace(" ",""))  #this will remove the unwanted spaces and will convert the string in lower case. 

transform_features=['name','director','actors','listed_in','description']
netflix_data=netflix_data[transform_features]

for n in transform_features:
    netflix_data[n]=netflix_data[n].apply(clean_data)

def create_soup(x):
    movie_title=str(x['name'].lower().replace(" ",""))
    return movie_title+' '+str(x['director'])+' '+str(x['actors'])+' '+str(x['listed_in'])+' '+str(x['description'])

netflix_data['soup']=netflix_data.apply(create_soup,axis=1)
#it will merge the text together into one long string,without space as we removed it in previous step.

from sklearn.feature_extraction.text import CountVectorizer
# CountVectorizer converts text i.e. raw words in SOUP into number. -->
from sklearn.metrics.pairwise import cosine_similarity
# cosine_similarity is also called MatchMaker i.e. it calculates similarity score b/w every single movie in your dataset. -->

# This builds our vocabulary list and converts our text "soup" column into a massive grid of numbers. -->
count=CountVectorizer(stop_words='english')

# We are setting up our text translator and telling it to ignore stop words like('and','the','is' or 'in') as they are common words -->
count_matrix=count.fit_transform(netflix_data['soup'])
global cosine_sim2

# This compares every single row in our grid against every other row to find matching word patterns. -->
cosine_sim2=cosine_similarity(count_matrix,count_matrix)

netflix_data=netflix_data.reset_index(drop=True)
netflix_data['name_clean']=netflix_data['name'].astype(str).apply(lambda x: x.replace(' ','').lower())

indices=pd.Series(netflix_data.index,index=netflix_data['name_clean'])

def get_recommendations_new(title,cosine_sim=cosine_sim2):
    title=str(title).replace(' ','').lower()
    if title not in indices:
        return pd.DataFrame(columns=['name','director','actors','listed_in','description'])
    idx=indices[title]
    #Get the pairwise similarity scores of all movies with that movie -->
    sim_scores=list(enumerate(cosine_sim2[idx]))
    # Sort the movies based on the similarity scores -->
    sim_scores=sorted(sim_scores,key=lambda x: x[1],reverse=True)
    # Get the scores of the 10 most similar movies -->
    sim_scores=sim_scores[1:11]
    # Get the movie indices -->
    movie_indices=[i[0] for i in sim_scores]
    # Return the top 10 most similar movies -->
    final_recommendations=netflix_overall_data.iloc[movie_indices].copy()
    #Converts 'result' from a 1D Pandas Series(a single column) into a 2D DataFrame(table format). -->
    result=final_recommendations[['name','director','actors','listed_in']]
    # completely deletes the newly created 'index' column from the table. -->
    return result

base_dir=r"C:\Users\komal\OneDrive\Desktop\MY  PROJECT WORKS\Netflix_Recommendation_System"
template_dir=os.path.join(base_dir,'templates')
app = Flask(__name__,template_folder=template_dir)

@app.route('/')
def index():
    return render_template('index.html') 
@app.route('/getvalue',methods=['POST'])
def getvalue():
    moviename = request.form['moviename']
    try:
        # Try to calculate movie suggestions using your model logic
        result_df = get_recommendations_new(moviename, cosine_sim2)
        if result_df.empty:
            error_msg=f"Sorry, we couldn't find any recommendations for '{moviename}'. Please verify the spelling or try another title!"
            return render_template('result.html', error=error_msg, tables=[],titles=[])
        # If found, send the data table to your results screen
        return render_template('result.html', tables=[result_df.to_html(classes='data',index=False)], titles=result_df.columns.values)
        
    except Exception as e:
        # If the movie name doesn't exist in the data frame matrix, catch the error!
        error_msg = f"An unexpected processing error occurred:{str(e)}"
        return render_template('result.html', error=error_msg, tables=[],titles=[])

if __name__ == '__main__':
    app.run(debug=True)
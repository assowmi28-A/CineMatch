# CineMatch

CineMatch is a movie discovery and recommendation web app built with [Streamlit](https://streamlit.io/). Users can sign up and sign in, pick favourite movies, explore similar movie recommendations with similarity scores, manage a personal watchlist, and track or clear their recommendation history.

## Features

* **User authentication:** Sign up, sign in, session header (`Signed in as ...`), and logout flow.
* **Movie discovery & similarity recommendations:** Select favourite movies (such as *Mouna Ragam* or *96*) and generate similar movie recommendations complete with posters, genres, ratings, similarity percentages, and movie details.
* **Watchlist management:** Add or remove movies in **My Watchlist**, with a clear empty state and next-step guidance when empty.
* **Recommendation history:** View past recommendations, clear history with a confirmation prompt and confirmation feedback, and see a clear empty state when no history exists.
* **Configuration & environment safety:** Loads API keys and configuration values via environment variables or Streamlit secrets without hardcoded secrets.

## Setup and Run Locally

1. Clone the repository and open the project folder:
   ```bash
   git clone [https://github.com/assowmi28-A/CineMatch.git](https://github.com/assowmi28-A/CineMatch.git)
   cd CineMatch

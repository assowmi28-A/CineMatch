
import streamlit as st
import pandas as pd
import requests
import os
import sqlite3
import hashlib
import hmac
import re
import bcrypt

from contextlib import contextmanager
from pathlib import Path
from html import escape
from dotenv import load_dotenv

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="CineMatch | Movie Discovery",
    page_icon="🎬",
    layout="wide"
)


# ---------------- TMDB API ----------------

BASE_DIR = Path(__file__).parent

load_dotenv(dotenv_path=BASE_DIR / ".env")


def get_config_value(name):

    environment_value = os.getenv(name)

    if environment_value and environment_value.strip():
        return environment_value.strip()

    try:
        secret_value = st.secrets.get(name)

    except FileNotFoundError:
        return None

    except ValueError:
        st.error(
            "Streamlit secrets could not be read. Check the TOML syntax "
            "in your secrets configuration."
        )
        return None

    if secret_value is None:
        return None

    if not isinstance(secret_value, str):
        st.error(
            f"{name} must be a string in environment variables or "
            "Streamlit secrets."
        )
        return None

    secret_value = secret_value.strip()
    return secret_value or None


TMDB_API_KEY = get_config_value("TMDB_API_KEY")

database_path_setting = get_config_value("CINEMATCH_DATABASE_PATH")

if database_path_setting:
    configured_database_path = Path(database_path_setting).expanduser()
    DATABASE_PATH = (
        configured_database_path
        if configured_database_path.is_absolute()
        else BASE_DIR / configured_database_path
    )

else:
    DATABASE_PATH = BASE_DIR / "cinematch.db"

if not TMDB_API_KEY:
    st.info(
        "TMDB_API_KEY is not configured. Movie discovery and recommendations "
        "will still work, but TMDB poster lookups are unavailable. Set it in "
        "the environment, .env, or Streamlit secrets."
    )


# ---------------- USER AND WATCHLIST DATABASE ----------------

@contextmanager
def watchlist_database_connection():

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    try:
        yield connection
        connection.commit()

    except sqlite3.Error:
        connection.rollback()
        raise

    finally:
        connection.close()


def create_watchlist_table(connection):

    connection.execute("""
        CREATE TABLE watchlist (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
            title TEXT NOT NULL COLLATE NOCASE,
            genre TEXT NOT NULL DEFAULT '',
            rating TEXT NOT NULL DEFAULT '',
            poster_url TEXT NOT NULL DEFAULT '',
            added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)


def initialize_database():

    with watchlist_database_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user'
                    CHECK (role IN ('user', 'admin')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        user_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(users)")
        }

        if "role" not in user_columns:
            connection.execute("""
                ALTER TABLE users
                ADD COLUMN role TEXT NOT NULL DEFAULT 'user'
                    CHECK (role IN ('user', 'admin'))
            """)

        watchlist_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(watchlist)"
            )
        }

        if not watchlist_columns:
            create_watchlist_table(connection)

        elif "user_id" not in watchlist_columns:
            connection.execute(
                "ALTER TABLE watchlist RENAME TO watchlist_legacy"
            )
            create_watchlist_table(connection)

            connection.execute("""
                INSERT INTO watchlist (
                    user_id, title, genre, rating, poster_url, added_at
                )
                SELECT
                    NULL,
                    title,
                    COALESCE(genre, ''),
                    COALESCE(rating, ''),
                    COALESCE(poster_url, ''),
                    COALESCE(added_at, CURRENT_TIMESTAMP)
                FROM watchlist_legacy
            """)

            connection.execute("DROP TABLE watchlist_legacy")

        connection.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_watchlist_user_title
            ON watchlist (user_id, title COLLATE NOCASE)
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS recommendation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                movie_id INTEGER NOT NULL,
                movie_title TEXT NOT NULL,
                rating TEXT NOT NULL DEFAULT '',
                poster_url TEXT NOT NULL DEFAULT '',
                recommended_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_recommendation_history_user_date
            ON recommendation_history (user_id, recommended_at DESC, id DESC)
        """)


def hash_password(password):

    password_bytes = hashlib.sha256(
        b"CineMatch password\x00" + password.encode("utf-8")
    ).hexdigest().encode("ascii")
    password_hash = bcrypt.hashpw(password_bytes, bcrypt.gensalt())

    return f"bcrypt_sha256${password_hash.decode('ascii')}"


def verify_password(password, stored_hash):

    if not isinstance(password, str) or not isinstance(stored_hash, str):
        return False

    if stored_hash.startswith("bcrypt_sha256$"):
        _, _, encoded_hash = stored_hash.partition("$")

        try:
            password_bytes = hashlib.sha256(
                b"CineMatch password\x00" + password.encode("utf-8")
            ).hexdigest().encode("ascii")
            return bcrypt.checkpw(
                password_bytes,
                encoded_hash.encode("ascii")
            )

        except (ValueError, TypeError):
            return False

    if not stored_hash.startswith("pbkdf2_sha256$"):
        return False

    try:
        algorithm, iterations_text, salt_text, expected_hash_text = (
            stored_hash.split("$")
        )
        iterations = int(iterations_text)
        salt = bytes.fromhex(salt_text)
        expected_hash = bytes.fromhex(expected_hash_text)

        if algorithm != "pbkdf2_sha256" or not 100_000 <= iterations <= 2_000_000:
            return False

    except (ValueError, TypeError):
        return False

    candidate_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations
    )

    return hmac.compare_digest(candidate_hash, expected_hash)


def register_user(username, password):

    password_hash = hash_password(password)

    with watchlist_database_connection() as connection:
        existing_user_count = connection.execute(
            "SELECT COUNT(*) FROM users"
        ).fetchone()[0]

        cursor = connection.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, password_hash)
        )
        user_id = cursor.lastrowid

        if existing_user_count == 0:
            connection.execute(
                "UPDATE watchlist SET user_id = ? WHERE user_id IS NULL",
                (user_id,)
            )

    return {
        "user_id": user_id,
        "username": username,
        "role": "user"
    }


def authenticate_user(username, password):

    with watchlist_database_connection() as connection:
        user = connection.execute("""
            SELECT id, username, password_hash, role
            FROM users
            WHERE username = ?
        """, (username.strip(),)).fetchone()

    if user is None:
        hash_password(password)
        return None

    stored_hash = user["password_hash"]

    if not verify_password(password, stored_hash):
        return None

    if stored_hash.startswith("pbkdf2_sha256$"):
        with watchlist_database_connection() as connection:
            connection.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (hash_password(password), user["id"])
            )

    return {
        "user_id": user["id"],
        "username": user["username"],
        "role": user["role"]
    }


def get_user_role(user_id):

    with watchlist_database_connection() as connection:
        user = connection.execute(
            "SELECT role FROM users WHERE id = ?",
            (user_id,)
        ).fetchone()

    return None if user is None else user["role"]


def get_admin_dashboard_stats(movie_count):

    with watchlist_database_connection() as connection:
        totals = connection.execute("""
            SELECT
                (SELECT COUNT(*) FROM users) AS total_users,
                (SELECT COUNT(*) FROM watchlist) AS total_watchlist_entries,
                (SELECT COUNT(*) FROM recommendation_history)
                    AS total_recommendations
        """).fetchone()

        most_recommended = connection.execute("""
            SELECT movie_id, movie_title, COUNT(*) AS recommendation_count
            FROM recommendation_history
            GROUP BY movie_id, movie_title
            ORDER BY recommendation_count DESC,
                     movie_title COLLATE NOCASE,
                     movie_id
            LIMIT 5
        """).fetchall()

    return {
        "total_users": totals["total_users"],
        "total_movies": movie_count,
        "total_watchlist_entries": totals["total_watchlist_entries"],
        "total_recommendations": totals["total_recommendations"],
        "most_recommended": most_recommended
    }


def get_watchlist_movies(user_id):

    with watchlist_database_connection() as connection:
        return connection.execute("""
            SELECT title, genre, rating, poster_url
            FROM watchlist
            WHERE user_id = ?
            ORDER BY added_at DESC, title COLLATE NOCASE
        """, (user_id,)).fetchall()


def save_recommendation_history(user_id, recommendations):

    with watchlist_database_connection() as connection:
        connection.executemany("""
            INSERT INTO recommendation_history (
                user_id, movie_id, movie_title, rating, poster_url
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            (
                user_id,
                movie_id,
                movie_title,
                rating,
                poster_url
            )
            for movie_id, movie_title, rating, poster_url in recommendations
        ))


def get_recommendation_history(user_id):

    with watchlist_database_connection() as connection:
        return connection.execute("""
            SELECT movie_id, movie_title, rating, poster_url, recommended_at
            FROM recommendation_history
            WHERE user_id = ?
            ORDER BY recommended_at DESC, id DESC
        """, (user_id,)).fetchall()


def clear_recommendation_history(user_id):

    with watchlist_database_connection() as connection:
        connection.execute(
            "DELETE FROM recommendation_history WHERE user_id = ?",
            (user_id,)
        )


def add_watchlist_movie(user_id, title, genre, rating, poster_url):

    with watchlist_database_connection() as connection:
        cursor = connection.execute("""
            INSERT OR IGNORE INTO watchlist (
                user_id, title, genre, rating, poster_url
            )
            VALUES (?, ?, ?, ?, ?)
        """, (user_id, title, genre, rating, poster_url))

        return cursor.rowcount == 1


def remove_watchlist_movie(user_id, title):

    with watchlist_database_connection() as connection:
        cursor = connection.execute(
            "DELETE FROM watchlist WHERE user_id = ? AND title = ?",
            (user_id, title)
        )

        return cursor.rowcount == 1


try:
    initialize_database()

except sqlite3.Error:
    st.error(
        "CineMatch couldn't initialize its database. Check the configured "
        "database path and permissions."
    )
    st.stop()


# ---------------- FETCH MOVIE POSTER ----------------

@st.cache_data(ttl=86400)
def get_movie_poster(movie_title, api_key):

    if not isinstance(movie_title, str) or not movie_title.strip():
        return ""

    if not isinstance(api_key, str) or not api_key.strip():
        return ""

    try:
        url = "https://api.themoviedb.org/3/search/movie"

        params = {
            "api_key": api_key.strip(),
            "query": movie_title.strip()
        }

        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()

        payload = response.json()

        if not isinstance(payload, dict):
            return ""

        results = payload.get("results", [])

        if not isinstance(results, list):
            return ""

        for result in results:
            if not isinstance(result, dict):
                continue

            poster_path = result.get("poster_path")

            if isinstance(poster_path, str) and poster_path.strip():
                return "https://image.tmdb.org/t/p/w500" + poster_path.strip()

    except (requests.RequestException, ValueError):
        print("TMDB poster lookup failed; using the poster placeholder.")

    return ""


def render_watchlist_page(user_id):

    st.markdown(
        '<div class="section-title">❤️ My Watchlist</div>',
        unsafe_allow_html=True
    )

    try:
        watchlist = get_watchlist_movies(user_id)

    except sqlite3.Error:
        st.error("We couldn't load your watchlist. Please refresh and try again.")
        return

    if not watchlist:

        st.info(
            "Your watchlist is empty. Add movies from Discover Movies "
            "to see them here."
        )
        return

    for position, saved_movie in enumerate(watchlist):

        poster_url = str(saved_movie["poster_url"]).strip()

        if not poster_url.startswith(("https://", "http://")):
            poster_url = get_movie_poster(
                saved_movie["title"],
                TMDB_API_KEY
            )

        with st.container(key=f"watchlist-item-{position}"):

            poster_column, details_column, action_column = st.columns([1, 4, 1])

            with poster_column:

                if poster_url:
                    st.image(
                        poster_url,
                        width=110
                    )

                else:
                    st.markdown("🎬")

            with details_column:

                st.markdown(
                    f"### {escape(saved_movie['title'])}"
                )

                if saved_movie["rating"]:
                    st.write(f"⭐ Rating: {saved_movie['rating']}")

                else:
                    st.write("⭐ Not rated")

            with action_column:

                if st.button(
                    "🗑️ Remove from Watchlist",
                    key=f"remove-watchlist-{position}",
                    use_container_width=True
                ):
                    try:
                        remove_watchlist_movie(
                            user_id,
                            saved_movie["title"]
                        )

                    except sqlite3.Error:
                        st.error(
                            "We couldn't remove that movie. Please try again."
                        )

                    else:
                        st.rerun()


def render_recommendation_history_page(user_id):

    st.markdown(
        '<div class="section-title">🕘 Recommendation History</div>',
        unsafe_allow_html=True
    )

    try:
        history = get_recommendation_history(user_id)

    except sqlite3.Error:
        st.error(
            "We couldn't load your recommendation history. "
            "Please refresh and try again."
        )
        return

    if st.session_state.pop("recommendation_history_cleared", False):
        st.success("Your recommendation history has been cleared.")

    if "confirm_clear_recommendation_history" not in st.session_state:
        st.session_state["confirm_clear_recommendation_history"] = False

    if st.button(
        "🗑️ Clear History",
        key="clear-recommendation-history"
    ):
        st.session_state["confirm_clear_recommendation_history"] = True

    if st.session_state["confirm_clear_recommendation_history"]:
        st.warning("Are you sure you want to clear your recommendation history?")
        confirm_column, cancel_column = st.columns(2)

        with confirm_column:
            if st.button(
                "Yes, clear history",
                key="confirm-clear-recommendation-history",
                use_container_width=True
            ):
                try:
                    clear_recommendation_history(user_id)

                except sqlite3.Error:
                    st.error(
                        "We couldn't clear your recommendation history. "
                        "Please try again."
                    )

                else:
                    st.session_state[
                        "confirm_clear_recommendation_history"
                    ] = False
                    st.session_state["recommendation_history_cleared"] = True
                    st.rerun()

        with cancel_column:
            if st.button(
                "Cancel",
                key="cancel-clear-recommendation-history",
                use_container_width=True
            ):
                st.session_state[
                    "confirm_clear_recommendation_history"
                ] = False
                st.rerun()

    if not history:
        st.info(
            "Your recommendation history is empty. Find similar movies "
            "to start building it."
        )
        return

    for position, saved_movie in enumerate(history):

        poster_url = str(saved_movie["poster_url"]).strip()

        if not poster_url.startswith(("https://", "http://")):
            poster_url = get_movie_poster(
                saved_movie["movie_title"],
                TMDB_API_KEY
            )

        with st.container(key=f"recommendation-history-item-{position}"):

            poster_column, details_column = st.columns([1, 5])

            with poster_column:
                if poster_url:
                    st.image(poster_url, width=110)

                else:
                    st.markdown("🎬")

            with details_column:
                st.markdown(f"### {escape(saved_movie['movie_title'])}")

                if saved_movie["rating"]:
                    st.write(f"⭐ Rating: {saved_movie['rating']}")

                else:
                    st.write("⭐ Not rated")

                st.caption(f"Recommended on: {saved_movie['recommended_at']}")


def render_admin_dashboard(stats):

    st.markdown(
        '<div class="section-title">🛡️ Admin Dashboard</div>',
        unsafe_allow_html=True
    )

    metrics = [
        ("Registered Users", stats["total_users"]),
        ("Movies Available", stats["total_movies"]),
        ("Watchlist Entries", stats["total_watchlist_entries"]),
        ("Recommendations Made", stats["total_recommendations"])
    ]

    metric_columns = st.columns(4)

    for column, (label, value) in zip(metric_columns, metrics):
        with column:
            st.markdown(
                f"""
                <div class="admin-metric-card">
                    <div class="admin-metric-label">{escape(label)}</div>
                    <div class="admin-metric-value">{escape(str(value))}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        '<div class="section-title">🍿 Most Recommended Movies</div>',
        unsafe_allow_html=True
    )

    if not stats["most_recommended"]:
        st.info("No recommendation history is available yet.")
        return

    for rank, movie in enumerate(stats["most_recommended"], start=1):
        st.markdown(
            f"""
            <div class="admin-ranking-card">
                <span class="admin-ranking-position">#{rank}</span>
                <span class="admin-ranking-title">
                    {escape(movie["movie_title"])}
                </span>
                <span class="admin-ranking-count">
                    {movie["recommendation_count"]} recommendations
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )


def start_authenticated_session(user):

    st.session_state["authenticated_user"] = user
    st.session_state["cinematch_page"] = "discover"
    st.session_state.pop("cine_match_recommendations", None)
    st.rerun()


def render_authentication_page():

    st.markdown("""
    <div class="hero">
        <h1>🎬 CineMatch</h1>
        <p>Discover your next favourite movie</p>
    </div>
    """, unsafe_allow_html=True)

    login_tab, signup_tab = st.tabs(["🔐 Login", "📝 Sign Up"])

    with login_tab:

        with st.form(
            "login-form",
            clear_on_submit=False,
            enter_to_submit=False
        ):

            login_username = st.text_input(
                "Username",
                key="auth-login-username",
                max_chars=32
            )

            login_password = st.text_input(
                "Password",
                type="password",
                key="auth-login-password",
                max_chars=1024
            )

            login_submitted = st.form_submit_button(
                "Login",
                use_container_width=True
            )

        if login_submitted:

            normalized_username = login_username.strip()

            if not normalized_username or not login_password:
                st.error("Enter your username and password.")

            else:
                try:
                    user = authenticate_user(
                        normalized_username,
                        login_password
                    )

                except (sqlite3.Error, TypeError, ValueError):
                    st.error("We couldn't log you in right now. Please try again.")

                else:
                    if user is None:
                        st.error("Invalid username or password.")

                    else:
                        start_authenticated_session(user)

    with signup_tab:

        with st.form(
            "signup-form",
            clear_on_submit=False,
            enter_to_submit=False
        ):

            signup_username = st.text_input(
                "Choose a username",
                key="auth-signup-username",
                max_chars=32
            )

            signup_password = st.text_input(
                "Create a password (at least 12 characters)",
                type="password",
                key="auth-signup-password",
                max_chars=1024
            )

            confirm_password = st.text_input(
                "Confirm password",
                type="password",
                key="auth-signup-confirm-password",
                max_chars=1024
            )

            signup_submitted = st.form_submit_button(
                "Create account",
                use_container_width=True
            )

        if signup_submitted:

            signup_username = signup_username.strip()

            if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", signup_username):
                st.error(
                    "Username must be 3-32 characters using letters, numbers, "
                    "periods, underscores, or hyphens."
                )

            elif len(signup_password) < 12:
                st.error("Choose a password with at least 12 characters.")

            elif not signup_password.strip():
                st.error("Password cannot contain only spaces.")

            elif signup_password != confirm_password:
                st.error("The passwords do not match.")

            else:
                try:
                    user = register_user(
                        signup_username,
                        signup_password
                    )

                except sqlite3.IntegrityError:
                    st.error("That username is already in use.")

                except (sqlite3.Error, TypeError, ValueError):
                    st.error(
                        "We couldn't create your account right now. "
                        "Please try again."
                    )

                else:
                    start_authenticated_session(user)


# ---------------- LOAD CSS ----------------

css_path = BASE_DIR / "static" / "style.css"

try:
    css = css_path.read_text(encoding="utf-8")

except (OSError, UnicodeError):
    st.warning("CineMatch couldn't load its styles; default styling will be used.")

else:
    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )


if "authenticated_user" not in st.session_state:
    st.session_state["authenticated_user"] = None

if st.session_state["authenticated_user"] is None:
    render_authentication_page()
    st.stop()

authenticated_user = st.session_state["authenticated_user"]

if (
    not isinstance(authenticated_user, dict)
    or not isinstance(authenticated_user.get("user_id"), int)
    or not isinstance(authenticated_user.get("username"), str)
    or not authenticated_user["username"].strip()
):
    st.session_state["authenticated_user"] = None
    st.warning("Your session could not be restored. Please log in again.")
    render_authentication_page()
    st.stop()

try:
    current_role = get_user_role(authenticated_user["user_id"])

except sqlite3.Error:
    st.error("We couldn't verify your account. Please log in again.")
    st.stop()

if current_role is None:
    st.session_state["authenticated_user"] = None
    st.session_state["cinematch_page"] = "discover"
    st.rerun()

authenticated_user["role"] = current_role
is_admin = current_role == "admin"


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_movies():

    data = pd.read_csv(BASE_DIR / "movies.csv")

    return data.reset_index(drop=True)


try:
    movies = load_movies()

except (OSError, ValueError, UnicodeDecodeError):
    st.error(
        "We couldn't load the movie catalog. Check that movies.csv exists "
        "and contains valid data."
    )
    st.stop()


required_columns = [
    "title", "genre", "description", "rating"
]

missing_columns = [
    column
    for column in required_columns
    if column not in movies.columns
]

if missing_columns:
    st.error(
        "The movie catalog is missing required columns: "
        + ", ".join(missing_columns)
        + "."
    )
    st.stop()

if movies.empty:
    st.error("The movie catalog is empty. Add movies to movies.csv and try again.")
    st.stop()

movies["title"] = movies["title"].fillna("").astype(str).str.strip()
movies["genre"] = movies["genre"].fillna("").astype(str)
movies["description"] = movies["description"].fillna("").astype(str)

if not movies["title"].str.strip().ne("").any():
    st.error("The movie catalog has no usable movie titles.")
    st.stop()

# Add poster column if it does not exist

if "poster_url" not in movies.columns:
    movies["poster_url"] = ""


movies["poster_url"] = (
    movies["poster_url"]
    .fillna("")
    .astype(str)
)


movies["features"] = (
    movies["genre"].fillna("").astype(str) + " " +
    movies["description"].fillna("").astype(str)
)


# ---------------- MACHINE LEARNING MODEL ----------------

@st.cache_resource
def create_model(features):

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(features)

    return cosine_similarity(matrix)


try:
    similarity = create_model(
        tuple(movies["features"].tolist())
    )

except ValueError:
    st.error(
        "Movie recommendations are unavailable because the catalog has no "
        "usable genre or description text."
    )
    st.stop()


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🎬 CineMatch</h1>
    <p>Discover your next favourite movie</p>
</div>
""", unsafe_allow_html=True)


if "cinematch_page" not in st.session_state:
    st.session_state["cinematch_page"] = "discover"

navigation_columns = st.columns(
    [1.35, 1.35, 2.0, 1.6, 1.3, 1.0]
    if is_admin
    else [1.5, 1.5, 2.3, 1.6, 1.1]
)

with navigation_columns[0]:
    if st.button(
        "🎬 Discover Movies",
        key="nav-discover",
        use_container_width=True
    ):
        st.session_state["cinematch_page"] = "discover"

with navigation_columns[1]:
    if st.button(
        "❤️ My Watchlist",
        key="nav-watchlist",
        use_container_width=True
    ):
        st.session_state["cinematch_page"] = "watchlist"

with navigation_columns[2]:
    if st.button(
        "🕘 Recommendation History",
        key="nav-recommendation-history",
        use_container_width=True
    ):
        st.session_state["cinematch_page"] = "recommendation_history"

if is_admin:
    with navigation_columns[3]:
        if st.button(
            "🛡️ Admin Dashboard",
            key="nav-admin-dashboard",
            use_container_width=True
        ):
            st.session_state["cinematch_page"] = "admin_dashboard"

account_column = 4 if is_admin else 3
logout_column = 5 if is_admin else 4

with navigation_columns[account_column]:
    st.markdown(
        f"Signed in as **{escape(authenticated_user['username'])}**"
    )

with navigation_columns[logout_column]:
    if st.button(
        "🚪 Logout",
        key="nav-logout",
        use_container_width=True
    ):
        st.session_state["authenticated_user"] = None
        st.session_state["cinematch_page"] = "discover"
        st.session_state.pop("cine_match_recommendations", None)
        st.session_state["confirm_clear_recommendation_history"] = False
        st.rerun()

if st.session_state["cinematch_page"] == "admin_dashboard":
    try:
        if get_user_role(authenticated_user["user_id"]) != "admin":
            st.session_state["cinematch_page"] = "discover"
            st.error("Access denied. Admin permissions are required.")
            st.stop()

        admin_stats = get_admin_dashboard_stats(len(movies))

    except sqlite3.Error:
        st.error("We couldn't load the admin dashboard. Please try again.")
        st.stop()

    render_admin_dashboard(admin_stats)
    st.divider()
    st.markdown(
        "<center>🎬 CineMatch | Discover Your Next Favourite Movie</center>",
        unsafe_allow_html=True
    )
    st.stop()

if st.session_state["cinematch_page"] == "watchlist":
    render_watchlist_page(authenticated_user["user_id"])
    st.divider()
    st.markdown(
        "<center>🎬 CineMatch | Discover Your Next Favourite Movie</center>",
        unsafe_allow_html=True
    )
    st.stop()

if st.session_state["cinematch_page"] == "recommendation_history":
    render_recommendation_history_page(authenticated_user["user_id"])
    st.divider()
    st.markdown(
        "<center>🎬 CineMatch | Discover Your Next Favourite Movie</center>",
        unsafe_allow_html=True
    )
    st.stop()


# ---------------- SEARCH ----------------

st.markdown(
    '<div class="section-title">🔍 Find Your Movie</div>',
    unsafe_allow_html=True
)


search = st.text_input(
    "Search movie",
    placeholder="Type a movie name..."
)


# ---------------- GENRE FILTER ----------------

all_genres = sorted(
    set(
        genre.strip()
        for value in movies["genre"].dropna()
        for genre in str(value).replace("|", ",").split(",")
        if genre.strip()
    )
)


selected_genre = st.selectbox(
    "🎭 Choose Movie Genre",
    ["All Genres"] + all_genres
)


# ---------------- FILTER MOVIES ----------------

filtered_movies = movies[
    movies["title"].astype(str).str.contains(
        search,
        case=False,
        na=False,
        regex=False
    )
]


if selected_genre != "All Genres":

    filtered_movies = filtered_movies[
        filtered_movies["genre"].str.contains(
            selected_genre,
            case=False,
            regex=False,
            na=False
        )
    ]

filtered_movies = filtered_movies[
    filtered_movies["title"].str.strip().ne("")
]

if filtered_movies.empty:

    st.warning("No movies match your search and genre. Try another selection.")
    st.stop()


selected_movie = st.selectbox(
    "Choose your favourite movie",
    filtered_movies["title"].tolist()
)

st.caption(
    "Recommendations use your selected favorite movie; "
    "the Top Rated cards below are separate browsing picks."
)
find_similar_movies = st.button(
    f"✨ Find Movies Similar to {selected_movie}",
    key="find-similar-movies",
    use_container_width=True
)


# ---------------- TOP RATED MOVIES ----------------

st.divider()

st.markdown(
    '<div class="section-title">⭐ Top Rated Movies</div>',
    unsafe_allow_html=True
)


top_movies = movies.copy()

top_movies["rating"] = pd.to_numeric(
    top_movies["rating"],
    errors="coerce"
)


top_movies = top_movies.sort_values(
    by="rating",
    ascending=False
).head(5)


top_columns = st.columns(5)


for position, (_, movie) in enumerate(top_movies.iterrows()):

    title = escape(str(movie["title"]))
    genre = escape(str(movie["genre"]))
    rating = movie["rating"]

    poster_url = str(movie["poster_url"]).strip()

    # TMDB poster fallback

    if not poster_url.startswith(("https://", "http://")):

        poster_url = get_movie_poster(
            str(movie["title"]),
            TMDB_API_KEY
        )


    with top_columns[position]:

        if poster_url:

            st.image(
                poster_url,
                use_container_width=True
            )

        else:
            st.markdown("🎬")


        st.markdown(f"**{title}**")

        st.write(f"🎭 {genre}")


        if pd.notna(rating):
            st.write(f"⭐ {rating}")

        else:
            st.write("⭐ Not rated")


# ---------------- RECOMMENDATIONS ----------------

if "cine_match_recommendations" not in st.session_state:
    st.session_state["cine_match_recommendations"] = None

try:
    watchlist_titles = {
        row["title"].casefold()
        for row in get_watchlist_movies(authenticated_user["user_id"])
    }

except sqlite3.Error:
    st.error("We couldn't load your watchlist. Please refresh and try again.")
    st.stop()


if find_similar_movies:

    with st.spinner("Finding similar movies..."):
        matching_movie_indices = movies.index[
            movies["title"] == selected_movie
        ]

        if matching_movie_indices.empty:
            st.warning("That movie is no longer available. Please choose another.")
            st.stop()

        movie_index = matching_movie_indices[0]

        if movie_index >= len(similarity):
            st.error(
                "Recommendations are temporarily unavailable. "
                "Please refresh and try again."
            )
            st.stop()

        scores = list(
            enumerate(similarity[movie_index])
        )

        scores = sorted(
            scores,
            key=lambda item: item[1],
            reverse=True
        )

        selected_genres = set(
            genre.strip().lower()
            for genre in str(
                movies.iloc[movie_index]["genre"]
            ).replace("|", ",").split(",")
            if genre.strip()
        )

        recommendations = []

        for index, score in scores:
            if index == movie_index:
                continue

            candidate_genres = set(
                genre.strip().lower()
                for genre in str(
                    movies.iloc[index]["genre"]
                ).replace("|", ",").split(",")
                if genre.strip()
            )

            if selected_genres & candidate_genres:
                recommendations.append((index, score))

        recommendations = recommendations[:5]

        history_records = []
        for index, _score in recommendations:
            movie = movies.iloc[index]
            rating = (
                ""
                if pd.isna(movie["rating"])
                else str(movie["rating"]).strip()
            )
            poster_url = str(movie["poster_url"]).strip()
            if not poster_url.startswith(("https://", "http://")):
                poster_url = ""

            history_records.append((
                int(index) + 1,
                str(movie["title"]).strip(),
                rating,
                poster_url
            ))

        try:
            save_recommendation_history(
                authenticated_user["user_id"],
                history_records
            )

        except sqlite3.Error:
            st.error(
                "We couldn't save this recommendation to your history. "
                "You can still view the recommendations."
            )

        st.session_state["cine_match_recommendations"] = {
            "movie_title": selected_movie,
            "items": recommendations
        }


saved_recommendations = st.session_state.get("cine_match_recommendations")

if (
    not isinstance(saved_recommendations, dict)
    or not isinstance(saved_recommendations.get("movie_title"), str)
    or not isinstance(saved_recommendations.get("items"), list)
):
    saved_recommendations = None
    st.session_state["cine_match_recommendations"] = None

if (
    saved_recommendations is not None
    and saved_recommendations.get("movie_title") == selected_movie
):

    recommendations = saved_recommendations.get("items", [])

    st.divider()

    st.markdown(
        f'<div class="section-title">🍿 Movies Similar to {escape(str(selected_movie))}</div>',
        unsafe_allow_html=True
    )

    if not recommendations:

        st.warning("No movies found in the same genre.")

    else:

        columns = st.columns(3)


        for position, (index, score) in enumerate(recommendations):

            if position > 0 and position % 3 == 0:
                columns = st.columns(3)

            movie = movies.iloc[index]


            title = escape(
                str(movie["title"]).replace("*", "").strip()
            )

            genre = escape(str(movie["genre"]))

            rating = escape(str(movie["rating"]))


            poster_url = str(movie["poster_url"]).strip()


            # TMDB poster fallback

            if not poster_url.startswith(("https://", "http://")):

                poster_url = get_movie_poster(
                    str(movie["title"]),
                    TMDB_API_KEY
                )


            if poster_url:

                poster_html = f"""
                <img
                    src="{escape(poster_url)}"
                    alt="{title} poster"
                    class="poster-image"
                >
                """

            else:

                poster_html = """
                <div class="poster-placeholder">
                    🎬
                </div>
                """


            card_html = f"""

                <div class="movie-poster">
                    {poster_html}
                </div>

                <div class="movie-details">

                    <h3>{title}</h3>

                    <p class="genre">🎭 {genre}</p>

                    <div class="movie-stats">
                        <p class="rating">⭐ Rating: {rating}</p>

                        <p class="similarity">
                            ✨ Similarity: {score * 100:.2f}%
                        </p>
                    </div>

                </div>

            """


            # MOVIE CARD AND VIEW DETAILS

            with columns[position % 3]:

                with st.container(key=f"movie-card-{index}"):

                    st.html(card_html)

                    with st.popover(
                        "🎬 View Details",
                        use_container_width=True
                    ):

                        st.markdown(f"**{title}**")
                        st.markdown(f"🎭 **Genre:** {genre}")
                        st.markdown(f"⭐ **Rating:** {rating}")
                        st.markdown(
                            f"✨ **Similarity:** {score * 100:.2f}%"
                        )
                        st.caption("📝 Description")
                        st.write(movie["description"])

                    movie_title = str(movie["title"]).strip()

                    if movie_title.casefold() in watchlist_titles:
                        st.button(
                            "✅ In Watchlist",
                            key=f"add-watchlist-{index}",
                            use_container_width=True,
                            disabled=True
                        )

                    else:
                        if st.button(
                            "❤️ Add to Watchlist",
                            key=f"add-watchlist-{index}",
                            use_container_width=True
                        ):
                            movie_rating = (
                                ""
                                if pd.isna(movie["rating"])
                                else str(movie["rating"]).strip()
                            )

                            try:
                                added = add_watchlist_movie(
                                    authenticated_user["user_id"],
                                    movie_title,
                                    str(movie["genre"]),
                                    movie_rating,
                                    poster_url
                                )

                            except sqlite3.Error:
                                st.error(
                                    "We couldn't add that movie to your watchlist. "
                                    "Please try again."
                                )

                            else:
                                if added:
                                    st.rerun()

                                else:
                                    st.info("This movie is already in your watchlist.")


        st.success(
            "Recommendations generated successfully!"
        )


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center>🎬 CineMatch | Discover Your Next Favourite Movie</center>",
    unsafe_allow_html=True
)

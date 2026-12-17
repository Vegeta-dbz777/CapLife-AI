"""Privacy policy page, served at ?page=privacy so it shares the app's domain."""
from __future__ import annotations

import streamlit as st

LAST_UPDATED = "17 December 2026"
REPOSITORY_URL = "https://github.com/Vegeta-dbz777/CapLife-AI"


DESKTOP_POLICY = """
This is the **desktop version** of CapLife AI, a research prototype for monitoring aluminum electrolytic
capacitor health and predicting remaining useful life. It runs entirely on this computer.

### Your files stay on this computer

The app runs on this computer and is shown in a window on it. Files you open are read and processed
here, and nothing is sent over the internet: there is no sign-in, no online database and no usage
statistics.

### Updates

When the app opens, and about every 30 minutes while it is open, it checks the CapLife AI project's page
on GitHub for a newer version, if there is an internet connection. A newer version is installed the next
time the app opens. This check downloads a small file describing the latest version; nothing about you,
your files or your results is sent. Your saved datasets and models
are kept. Without internet the app opens as it is. To turn updates off, create an empty file named
`no-updates.txt` in this folder: `{folder}`

### Saved datasets and models

When you save a dataset or a trained model, it is kept in a file on this computer:

`{path}`

You can delete one item, or everything, at any time on the **My Data** page. Deleting the file above
removes all of them.

### Research use

Results are produced by research models, including a neural network trained on simulated
capacitors. They are not validated for maintenance or safety decisions.
"""


def render(app_url: str, desktop: bool = False) -> None:
    st.markdown(f"[← Back to CapLife AI]({app_url})")
    st.title("Privacy policy")
    st.caption(f"CapLife AI · last updated {LAST_UPDATED}")
    if desktop:
        from caplife.desktop import database_path
        st.markdown(DESKTOP_POLICY.format(path=database_path(), folder=database_path().parent))
        return
    st.markdown(f"""
CapLife AI is a research prototype for monitoring aluminum electrolytic capacitor health and
predicting remaining useful life. This page explains what the app does with your information.

### Using the app without signing in

You can use every analysis page without an account. Files you upload are processed in the
server's memory to produce results and are discarded afterwards. They are not saved, and the app
does not use them for any other purpose.

### Signing in with Google

Signing in is optional and only needed to save datasets. When you sign in, Google shares your
**name**, **email address** and a **unique account ID** with the app. CapLife AI uses them only to
show who is signed in and to keep your saved datasets separate from everyone else's. It does not
request access to your Gmail, Drive, contacts or any other Google data.

### Saved datasets

When you choose **Save this dataset to your account**, the app stores the CSV files you saved, the
name you gave them, the time you saved them and your account ID in its database. Only you can list,
open, download or delete them. You can delete one dataset, or everything, at any time on the
**My Data** page; deletion takes effect immediately.

### Sharing

CapLife AI does not sell your information, show advertising or share your data with anyone except
the services that run the app: Streamlit Community Cloud (hosting), Google (sign-in) and the
database provider that stores saved datasets. Those services process data on the app's behalf.

### Research use

Results are produced by research models, including a neural network trained on simulated
capacitors. They are not validated for maintenance or safety decisions.

### Contact

Questions or deletion requests can be raised through the project's
[GitHub repository]({REPOSITORY_URL}). Changes to this policy will be posted on this page.
""")

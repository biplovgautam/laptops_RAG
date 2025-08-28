import requests
from bs4 import BeautifulSoup


# simple webscrapping using BeautifulSoup
url = "https://www.geeksforgeeks.org"
# url = "https://www.laxmibeekeeping.com.np/" it can't work for this complex next.js website 
response = requests.get(url)
soup = BeautifulSoup(response.text, "html.parser")

# Extract all links
for link in soup.find_all("a"):
    print(link.get("href"))



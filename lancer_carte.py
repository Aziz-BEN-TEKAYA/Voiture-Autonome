"""Lance l'application carte depuis n'importe quel dossier : python projet/lancer_carte.py"""
import os
import runpy
import sys

ici = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ici)
os.chdir(ici)
runpy.run_module("app.serveur", run_name="__main__")

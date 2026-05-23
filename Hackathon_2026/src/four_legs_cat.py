# -*- coding: utf-8 -*-
"""
Created on Tue May 12 20:23:23 2026

@author: GROLET
"""

# -*- coding: utf-8 -*-
"""
Created on Tue May 12 19:41:17 2026

@author: GROLET
"""
import numpy as np
import matplotlib.pyplot as plt
from mechanical_creature_module import Bar, ContactPoint, Joint, Creature
from kinematic_engine_module import CreatureKinematicEngine
# from physic_engine_module import CreaturePhysicsEngine

plt.close('all')

# Création des barres
bars = [
    Bar("body", length=3.0, color="black"),
    Bar("leg_b1", color="green"),
    Bar("leg_b2", color="green"),
    Bar("subleg_b1", color="green"),
    Bar("subleg_b2", color="green"),
    Bar("leg_f1",  color="green"),
    Bar("leg_f2",  color="green"),
    Bar("subleg_f1", color="green"),
    Bar("subleg_f2", color="green"),
]

# Delcaration des points de contact potentiel
contacts = [
    ContactPoint("foot_1", bar=3, s=1.0),
    ContactPoint("foot_2", bar=4, s=1.0),
    ContactPoint("foot_3", bar=7, s=1.0),
    ContactPoint("foot_4", bar=8, s=1.0),
]

# avec actionement des joints
joints = [
    Joint("hip_b1", parent=0,  child=1, parent_s=0, angle=-2*np.pi/3, amplitude=np.pi/3, frequency=1.0, phase=0.0),
    Joint("hip_b2", parent=0,  child=2, parent_s=0, angle=-2*np.pi/3, amplitude=np.pi/3, frequency=1.0, phase = np.pi),
    Joint("keen_b1", parent=1, child=3, parent_s=1, angle=np.pi/3, amplitude=np.pi/6, frequency=1.0, phase = 2*np.pi/3),
    Joint("knee_b2", parent=2, child=4, parent_s=1, angle=np.pi/3, amplitude=np.pi/6, frequency=1.0, phase = np.pi/4 + np.pi),
    Joint("hip_f1", parent=0,  child=5, parent_s=1, angle=-2*np.pi/3, amplitude=np.pi/3, frequency=1.0, phase=np.pi),
    Joint("hip_f2", parent=0,  child=6, parent_s=1, angle=-2*np.pi/3, amplitude=np.pi/3, frequency=1.0, phase=0.0),
    Joint("keen_f1", parent=5, child=7, parent_s=1, angle=np.pi/3, amplitude=np.pi/6, frequency=1.0, phase = np.pi/4+np.pi),
    Joint("knee_f2", parent=6, child=8, parent_s=1, angle=np.pi/3, amplitude=np.pi/6, frequency=1.0, phase = np.pi/4),
]

# Creation de la Créature
creature = Creature(
    bars=bars,
    joints=joints,
    root_angle = 0,
)

creature.plot()
plt.show()

# anim = creature.animate_static()

# moteur cinématique
engine = CreatureKinematicEngine(creature, contacts=contacts, ground_y=0.0)
# positionne sur le sol
engine.place_on_ground(t=0.0)
# simule la trajectoire
history = engine.simulate()
# anime la trajectoire
anim = engine.animate_simulation(
     interval=20,
     xlim=(-5, 25),
     ylim=(-0.5, 5),
     show_names=False
)
plt.show()

# evalue le score et verifie des contraintes
results = engine.evaluate_challenge()

# print(results)
print("score =", results["score"])
print("valide =", results["valid"])
print("E =", results["energy"])

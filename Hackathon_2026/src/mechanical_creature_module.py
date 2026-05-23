# -*- coding: utf-8 -*-
"""
Created on Tue May 12 19:40:43 2026

@author: GROLET
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from matplotlib.animation import FuncAnimation


@dataclass
class ContactPoint:
    name: str
    bar: int
    s: float = 1.0   # 0 = début de barre, 1 = extrémité
    
@dataclass
class Bar:
    name: str
    length: float = 1.0
    mass: float = 5.0
    color: str = "k"


@dataclass
class Joint:
    name: str
    parent: int
    child: int
    parent_s: float = 1.0   # position d'attache sur la barre parent, entre 0 et 1

    angle: float = 0.0
    phase: float = 0.0
    amplitude: float = 0.0
    frequency: float = 1.0

    def get_angle(self, t=0.0):
        if self.frequency == 0:
            return self.angle + self.amplitude * t
        else:
            return self.angle + (1-np.exp(-10*t))*self.amplitude * np.sin(
                2 * np.pi * self.frequency * t + self.phase)
    
class Creature:
    def __init__(self, bars=None, joints=None, contacts=None,
                 root_position=(0.0, 0.0), root_angle=0.0, root_s = 0.5,
                 gravity=9.81):
        self.gravity = gravity
        self.bars = bars if bars is not None else []
        self.joints = joints if joints is not None else []
        self.contacts = contacts if contacts is not None else []

        self.root_position = np.array(root_position, dtype=float)
        self.root_angle = root_angle
        self.root_velocity = np.zeros(2)
        
        self.mass = sum(bar.mass for bar in self.bars)
        
        self.positions = None
        self.angles = None

    def add_bar(self, bar):
        self.bars.append(bar)
        return len(self.bars) - 1

    def add_joint(self, joint):
        self.joints.append(joint)

    def get_contact_positions(self, t=0.0):
        positions, _ = self.compute_geometry(t)
    
        contact_positions = []
    
        for contact in self.contacts:
            p0 = positions[contact.bar, 0]
            p1 = positions[contact.bar, 1]
            p = p0 + contact.s * (p1 - p0)
            contact_positions.append(p)
    
        return np.array(contact_positions)
    
    def compute_geometry(self, t=0.0):
        """
        Calcule les positions des extrémités des barres.
        
        Pour chaque barre i :
        positions[i, 0] = point de départ
        positions[i, 1] = point d'arrivée
        """

        n = len(self.bars)

        positions = np.zeros((n, 2, 2))
        angles = np.zeros(n)
        computed = np.zeros(n, dtype=bool)

        # Barre racine
        angles[0] = self.root_angle
        
        e0 = np.array([
            np.cos(angles[0]),
            np.sin(angles[0])
        ])
        
        L0 = self.bars[0].length
        
        positions[0, 0] = self.root_position - 0.5 * L0 * e0
        positions[0, 1] = self.root_position + 0.5 * L0 * e0
        
        computed[0] = True

        # Propagation dans l'arbre cinématique
        while not np.all(computed):
            progress = False

            for joint in self.joints:
                if computed[joint.parent] and not computed[joint.child]:
                    theta = angles[joint.parent] + joint.get_angle(t)

                    parent_p0 = positions[joint.parent, 0]
                    parent_p1 = positions[joint.parent, 1]
                    
                    positions[joint.child, 0] = parent_p0 + joint.parent_s * (parent_p1 - parent_p0) 
                    positions[joint.child, 1] = positions[joint.child, 0] + self.bars[joint.child].length * np.array([
                        np.cos(theta),
                        np.sin(theta)
                    ])

                    angles[joint.child] = theta
                    computed[joint.child] = True
                    progress = True

            if not progress:
                raise ValueError("La structure cinématique contient probablement une boucle ou une barre non connectée.")

        self.positions = positions
        self.angles = angles

        return positions, angles

    def get_center_of_mass(self, t=0.0):
        positions, _ = self.compute_geometry(t)
        
        total_mass = 0.0
        com = np.zeros(2)
        
        for i, bar in enumerate(self.bars):
            p0 = positions[i, 0]
            p1 = positions[i, 1]
            pc = 0.5 * (p0 + p1)
        
            m = bar.mass
            com += m * pc
            total_mass += m
        
        return com / total_mass

    def plot(self, t=0.0, ax=None, show_joints=True, show_names=True, show_com=True):   
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 4))

        positions, _ = self.compute_geometry(t)

        for i, bar in enumerate(self.bars):
            p0 = positions[i, 0]
            p1 = positions[i, 1]

            ax.plot(
                [p0[0], p1[0]],
                [p0[1], p1[1]],
                "-o",
                linewidth=3,
                color=bar.color
            )

            if show_names:
                pmid = 0.5 * (p0 + p1)
                ax.text(pmid[0], pmid[1], bar.name, fontsize=10)

        if show_joints:
            for joint in self.joints:
                parent_p0 = positions[joint.parent, 0]
                parent_p1 = positions[joint.parent, 1]
                p = parent_p0 + joint.parent_s * (parent_p1 - parent_p0)
                ax.plot(p[0], p[1], "ro", markersize=6)

        if show_com:
            com = self.get_center_of_mass(t)
            ax.plot(com[0], com[1], "ko", markersize=10, fillstyle="none")
            ax.plot(com[0], com[1], "kx", markersize=8)

        ax.set_aspect("equal")
        ax.grid(True)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"Creature at t = {t:.2f}")

        return ax

    def animate_static(self, t_final=3.0, n_frames=200, interval=30,
                       xlim=(-5, 5), ylim=(-5, 5), show_names=True, show_com=True ):
        """
        Anime la créature dans le vide, sans déplacement global.
        Seulement les joints motorisés bougent.
        """
        root_position_ref = np.array(self.root_position, dtype=float).copy()
        root_angle_ref = float(self.root_angle)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.set_aspect("equal")
        ax.grid(True)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        lines = []
        texts = []

        for bar in self.bars:
            line, = ax.plot([], [], "-o", linewidth=3, color=bar.color)
            lines.append(line)

            if show_names:
                text = ax.text(0, 0, bar.name, fontsize=10)
                texts.append(text)

        time_text = ax.text(
            0.02, 0.95, "", transform=ax.transAxes,
            fontsize=10, verticalalignment="top"
        )

        com_circle, = ax.plot([], [], "ko", markersize=10, fillstyle="none")
        com_cross, = ax.plot([], [], "kx", markersize=8)
        times = np.linspace(0, t_final, n_frames)

        def init():
            self.root_position = root_position_ref.copy()
            self.root_angle = root_angle_ref
            com_circle.set_data([], [])
            com_cross.set_data([], [])
            for line in lines:
                line.set_data([], [])
            time_text.set_text("")
            return lines + texts + [com_circle, com_cross, time_text]
        
        def update(frame):
            t = times[frame]
            self.root_position = root_position_ref.copy()
            self.root_angle = root_angle_ref
            positions, _ = self.compute_geometry(t)

            if show_com:
                com = self.get_center_of_mass(t)
                com_circle.set_data([com[0]], [com[1]])
                com_cross.set_data([com[0]], [com[1]])
            for i, line in enumerate(lines):
                p0 = positions[i, 0]
                p1 = positions[i, 1]
                line.set_data([p0[0], p1[0]], [p0[1], p1[1]])

                if show_names:
                    pmid = 0.5 * (p0 + p1)
                    texts[i].set_position((pmid[0], pmid[1]))

            time_text.set_text(f"t = {t:.2f} s")
            return lines + texts + [com_circle, com_cross, time_text]

        anim = FuncAnimation(
            fig,
            update,
            frames=n_frames,
            init_func=init,
            interval=interval,
            blit=True
        )

        return anim



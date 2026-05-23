# -*- coding: utf-8 -*-
"""
Created on Sat May 16 12:47:01 2026

@author: GROLET
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class CreatureKinematicEngine:
    def __init__(self, creature, contacts=None, ground_y=0.0):
        self.creature = creature
        self.contacts = contacts if contacts is not None else []

        self.ground_y = ground_y

        self.contact_active = [False for _ in self.contacts]
        self.contact_anchors = [None for _ in self.contacts]

        self.history = []
        
        self.root_velocity = np.zeros(2)
        self.root_angular_velocity = 0.0
        self.gravity = 9.81
        self.mass = sum(bar.mass for bar in self.creature.bars)
        self.inertia = 1.0
        self.previous_root_position = self.creature.root_position.copy()
        self.previous_root_angle = self.creature.root_angle

    def estimate_contact_forces_from_correction(self, correction, dt):
        """
        Pseudo-force équivalente associée à une correction géométrique.
        F ~ M * correction / dt²
        """
        if dt <= 0:
            return np.zeros(2)
    
        return self.mass * correction / dt**2
    
    
    
    def get_contact_positions(self, t):
        positions, _ = self.creature.compute_geometry(t)

        contact_positions = []

        for contact in self.contacts:
            p0 = positions[contact.bar, 0]
            p1 = positions[contact.bar, 1]
            p = p0 + contact.s * (p1 - p0)
            contact_positions.append(p)

        return np.array(contact_positions)

    def place_on_ground(self, t=0.0):
        p_contacts = self.get_contact_positions(t)

        if len(p_contacts) == 0:
            return

        y_min = np.min(p_contacts[:, 1])
        self.creature.root_position[1] += self.ground_y - y_min


    def solve_contact_constraints(self, t, dt = 0.01, contact_tol=0.02, release_height=0.15):
        """
        Solveur géométrique multi-contact.
        Tous les pieds proches du sol deviennent des appuis fixes.
        """
    
        p_contacts = self.get_contact_positions(t)
    
        if len(p_contacts) == 0:
            return np.zeros(2), []
    
        corrections = []
    
        for i, p in enumerate(p_contacts):
    
            # activation si le pied est proche du sol ou sous le sol
            if p[1] <= self.ground_y + contact_tol:
                if not self.contact_active[i]:
                    self.contact_active[i] = True
                    self.contact_anchors[i] = np.array([p[0], self.ground_y])
    
            # relâchement si le pied remonte franchement
            if self.contact_active[i] and p[1] > self.ground_y + release_height:
                self.contact_active[i] = False
                self.contact_anchors[i] = None
    
            # correction si actif
            if self.contact_active[i]:
                anchor = self.contact_anchors[i]
                correction = anchor - p
                corrections.append(correction)
    
        if len(corrections) > 0:
            correction_mean = np.mean(corrections, axis=0)
            contact_alpha = 0.4
            applied_correction = contact_alpha * correction_mean
            self.creature.root_position += applied_correction        
            return applied_correction, corrections
        else:
            return np.zeros(2), []
    
    
    
    
    def step(self, t, contact_tol=0.05, release_height=0.15):
        self.solve_contact_constraints(t, contact_tol=contact_tol,
                                       release_height=release_height)
    
        p_contacts = self.get_contact_positions(t)
    
        contact_infos = []
        for i, p in enumerate(p_contacts):
            contact_infos.append({
                "position": p.copy(),
                "velocity": np.zeros(2),
                "force": np.zeros(2),
                "active": self.contact_active[i]
            })
    
        self.history.append({
            "time": t,
            "root_position": self.creature.root_position.copy(),
            "root_angle": self.creature.root_angle,
            "contacts": contact_infos
        })
    
    
    def step_2(self, t, dt=0.01, contact_tol=0.03, release_height=0.15):
        root_before = self.creature.root_position.copy()
        angle_before = self.creature.root_angle
    
        # 1. solveur géométrique de contact
        correction, contact_corrections = self.solve_contact_constraints(
            t,
            dt,
            contact_tol=contact_tol,
            release_height=release_height
        )
    
        has_contact = len(contact_corrections) > 0
    
        # 2. pseudo-efforts de contact
        total_contact_force = self.estimate_contact_forces_from_correction(
            correction,
            dt
        )
    
        # 3. si aucun contact : vol libre
        if not has_contact:
            acc = np.array([0.0, -self.gravity])
            self.root_velocity += acc * dt
            self.creature.root_position += self.root_velocity * dt
    
            self.creature.root_angle += self.root_angular_velocity * dt
    
        else:
            # si contact : vitesse déduite du déplacement corrigé
            self.root_velocity = (
                self.creature.root_position - root_before
            ) / dt
    
            self.root_angular_velocity = (
                self.creature.root_angle - angle_before
            ) / dt
    
        # 4. infos contact
        p_contacts = self.get_contact_positions(t)
    
        contact_infos = []
        n_active = max(sum(self.contact_active), 1)
    
        for i, p in enumerate(p_contacts):
            if self.contact_active[i]:
                f = total_contact_force / n_active
            else:
                f = np.zeros(2)
    
            contact_infos.append({
                "position": p.copy(),
                "velocity": np.zeros(2),
                "force": f.copy(),
                "active": self.contact_active[i]
            })
    
        self.history.append({
            "time": t,
            "root_position": self.creature.root_position.copy(),
            "root_velocity": self.root_velocity.copy(),
            "root_angle": self.creature.root_angle,
            "root_angular_velocity": self.root_angular_velocity,
            "force": total_contact_force.copy(),
            "contacts": contact_infos
        })
        
    def simulate(self, t_final=30.0, dt=0.01, reset_history=True,
                 contact_tol=0.05, release_height=0.15):
        if reset_history:
            self.history = []

        n_steps = int(t_final / dt)

        for k in range(n_steps):
            t = k * dt
#            self.step(t, contact_tol=contact_tol, release_height=release_height)
            self.step_2(t, dt = dt, contact_tol=contact_tol, release_height=release_height)

        return self.history
    
    def animate_simulation(self, interval=30, xlim=None, ylim=(-1, 3),
                           show_names=False, show_ground=True, show_com=True):

        if len(self.history) == 0:
            raise ValueError("Il faut d'abord appeler engine.simulate(...).")

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.set_aspect("equal")
        ax.grid(True)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        xs = [h["root_position"][0] for h in self.history]

        if xlim is None:
            xlim = (min(xs) - 2, max(xs) + 2)

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

        if show_ground:
            ax.axhline(self.ground_y, linewidth=2)

        lines = []
        texts = []
        contact_markers = []

        for bar in self.creature.bars:
            line, = ax.plot([], [], "-o", linewidth=3, color=bar.color)
            lines.append(line)

            if show_names:
                text = ax.text(0, 0, bar.name, fontsize=9)
                texts.append(text)

        for _ in self.contacts:
            marker, = ax.plot([], [], "bo", markersize=6)
            contact_markers.append(marker)

        time_text = ax.text(
            0.02, 0.95, "", transform=ax.transAxes,
            fontsize=10, verticalalignment="top"
        )

        com_circle, = ax.plot([], [], "ko", markersize=10, fillstyle="none")
        com_cross, = ax.plot([], [], "kx", markersize=8)

        def init():
            for line in lines:
                line.set_data([], [])

            for marker in contact_markers:
                marker.set_data([], [])

            com_circle.set_data([], [])
            com_cross.set_data([], [])
            time_text.set_text("")

            return lines + texts + contact_markers + [com_circle, com_cross, time_text]

        def update(frame):
            h = self.history[frame]

            self.creature.root_position = h["root_position"].copy()
            self.creature.root_angle = h["root_angle"]

            t = h["time"]
            positions, _ = self.creature.compute_geometry(t)

            for i, line in enumerate(lines):
                p0 = positions[i, 0]
                p1 = positions[i, 1]
                line.set_data([p0[0], p1[0]], [p0[1], p1[1]])

                if show_names:
                    pmid = 0.5 * (p0 + p1)
                    texts[i].set_position((pmid[0], pmid[1]))

            if show_com:
                com = self.creature.get_center_of_mass(t)
                com_circle.set_data([com[0]], [com[1]])
                com_cross.set_data([com[0]], [com[1]])

            for i, marker in enumerate(contact_markers):
                p = h["contacts"][i]["position"]
                marker.set_data([p[0]], [p[1]])

                if h["contacts"][i]["active"]:
                    marker.set_color("red")
                else:
                    marker.set_color("blue")

            time_text.set_text(
                f"t = {t:.2f} s | x = {h['root_position'][0]:.2f}"
            )

            return lines + texts + contact_markers + [com_circle, com_cross, time_text]

        anim = FuncAnimation(
            fig,
            update,
            frames=len(self.history),
            init_func=init,
            interval=interval,
            blit=True
        )

        return anim
    
    def evaluate_challenge(self, A_max=np.pi, f_max=5.0, E_max=10.0):
        """
        Évalue automatiquement les critères du challenge à partir de l'history
        et de la créature courante.

        Critères :
        - distance parcourue en x
        - énergie simplifiée sum(A_i^2 f_i^2)
        - nombre de barres
        - respect des limites A_i, f_i, E, N_bars
        """

        if len(self.history) == 0:
            raise ValueError("Il faut d'abord lancer engine.simulate(...).")

        # --- Distance parcourue ---
        x0 = self.history[0]["root_position"][0]
        xf = self.history[-1]["root_position"][0]
        distance = xf - x0

        t0 = self.history[0]["time"]
        tf = self.history[-1]["time"]
        duration = tf - t0

        mean_speed = distance / duration if duration > 0 else 0.0

        # --- Nombre de barres ---
        n_bars = len(self.creature.bars)

        # --- Énergie simplifiée ---
        energy = 0.0
        joint_infos = []

        for joint in self.creature.joints:
            A = abs(joint.amplitude)
            f = abs(joint.frequency)
            if f == 0:
                e_i = A**2/2
            else:
                e_i = A**2 * f**2
            energy += e_i

            joint_infos.append({
                "name": joint.name,
                "amplitude": A,
                "frequency": f,
                "energy": e_i,
                "valid_amplitude": A <= A_max,
                "valid_frequency": f <= f_max,
            })

        # --- Validation globale ---
        valid_n_bars = n_bars <= 15
        valid_energy = energy <= E_max
        valid_amplitudes = all(j["valid_amplitude"] for j in joint_infos)
        valid_frequencies = all(j["valid_frequency"] for j in joint_infos)

        valid = (
            valid_n_bars
            and valid_energy
            and valid_amplitudes
            and valid_frequencies
        )

        results = {
            "valid": valid,
            "score": distance,
            "distance": distance,
            "duration": duration,
            "mean_speed": mean_speed,
            "energy": energy,
            "E_max": E_max,
            "n_bars": n_bars,
            "n_bars_max": 15,
            "A_max": A_max,
            "f_max": f_max,
            "valid_n_bars": valid_n_bars,
            "valid_energy": valid_energy,
            "valid_amplitudes": valid_amplitudes,
            "valid_frequencies": valid_frequencies,
            "joints": joint_infos,
        }

        return results 
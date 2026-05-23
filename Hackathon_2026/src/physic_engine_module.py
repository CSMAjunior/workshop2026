# -*- coding: utf-8 -*-
"""
Created on Sat May 16 12:50:06 2026

@author: GROLET
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class CreaturePhysicsEngine:
    def __init__(self, creature, contacts=None, gravity=10,
                 ground_y=0.0, k_ground=2000.0, c_ground=80.0,
                 mu=1.0):

        self.creature = creature
        self.contacts = contacts if contacts is not None else []
        self.contact_active = [False for _ in self.contacts]
        self.contact_anchors = [None for _ in self.contacts]

        self.gravity = gravity
        self.ground_y = ground_y
        self.k_ground = k_ground
        self.c_ground = c_ground
        self.mu = mu

        self.mass = sum(bar.mass for bar in self.creature.bars)

        self.root_velocity = np.zeros(2)
        self.root_angular_velocity = 0.0
        self.inertia = self.estimate_inertia()
        
        self.history = []

    def estimate_inertia(self):
        """
        Inertie grossière autour de la racine.
        Approximation volontairement simple.
        """
        positions, _ = self.creature.compute_geometry(0.0)
    
        I = 0.0
        root = self.creature.root_position
    
        for i, bar in enumerate(self.creature.bars):
            p0 = positions[i, 0]
            p1 = positions[i, 1]
            pc = 0.5 * (p0 + p1)
    
            r = pc - root
            m = bar.mass
            L = bar.length
            
            I_bar_center = m * L**2 / 12
            I += I_bar_center + m * np.dot(r, r)
        return I
    
    def get_contact_positions(self, t):
        positions, _ = self.creature.compute_geometry(t)

        contact_positions = []

        for contact in self.contacts:
            p0 = positions[contact.bar, 0]
            p1 = positions[contact.bar, 1]
            p = p0 + contact.s * (p1 - p0)
            contact_positions.append(p)

        return np.array(contact_positions)
    
    def solve_sticking_contacts(self, t, contact_tol=1e-2, release_height=0.1, alpha=1.0):
        if len(self.contacts) == 0:
            return
    
        positions, _ = self.creature.compute_geometry(t)
    
        corrections = []
    
        for i, contact in enumerate(self.contacts):
            p0 = positions[contact.bar, 0]
            p1 = positions[contact.bar, 1]
            p = p0 + contact.s * (p1 - p0)
    
            # pied proche du sol ou sous le sol
            near_ground = p[1] <= self.ground_y + contact_tol
    
            # relâchement si le pied est franchement remonté
            if self.contact_active[i] and p[1] > self.ground_y + release_height:
                self.contact_active[i] = False
                self.contact_anchors[i] = None
    
            if near_ground:
                if not self.contact_active[i]:
                    self.contact_active[i] = True
                    self.contact_anchors[i] = np.array([p[0], self.ground_y])
    
            if self.contact_active[i]:
                anchor = self.contact_anchors[i]
                correction = anchor - p
                corrections.append(correction)
    
        if len(corrections) > 0:
            correction_mean = np.mean(corrections, axis=0)
            self.creature.root_position += alpha * correction_mean
    
            self.root_velocity[:] = 0.0
                
    def project_active_contact_velocities(self, t, dt, contact_tol=1e-3):
        """
        Projection de vitesse sans pénalité :
        impose v_contact = 0 aux contacts actifs.
        """
        
        positions, _ = self.creature.compute_geometry(t)
        com = self.creature.get_center_of_mass(t)
        
        A_rows = []
        b_rows = []
        
        for contact in self.contacts:
            p0 = positions[contact.bar, 0]
            p1 = positions[contact.bar, 1]
            p = p0 + contact.s * (p1 - p0)
        
            penetration = self.ground_y - p[1]
        
            if penetration > -contact_tol:
                r = p - com
        
                # vitesse actuelle du point due au solide global
                v_p = self.root_velocity + self.root_angular_velocity * np.array([-r[1], r[0]])
        
                # contrainte vx = 0
                A_rows.append([1.0, 0.0, -r[1]])
                b_rows.append(-v_p[0])
        
                # contrainte vy = 0
                A_rows.append([0.0, 1.0,  r[0]])
                b_rows.append(-v_p[1])
        
        if len(A_rows) == 0:
            return
        
        A = np.array(A_rows)
        b = np.array(b_rows)
        
        # Moindres carrés si plusieurs contacts actifs
        delta, *_ = np.linalg.lstsq(A, b, rcond=None)
        
        self.root_velocity += delta[:2]
        self.root_angular_velocity += delta[2]    
    
    def project_contact_velocity(self, t, dt, contact_tol=1e-3):
        """
        Correction cinématique simple :
        si un contact est actif, on corrige la vitesse globale pour réduire
        la vitesse du point de contact.
    
        Version volontairement simple : on corrige surtout la translation.
        """
    
        if len(self.contacts) == 0:
            return
    
        p_now = self.get_contact_positions(t)
        p_prev = self.get_contact_positions(t - dt)
        v_contacts = (p_now - p_prev) / dt
    
        active_indices = []
    
        for i, p in enumerate(p_now):
            penetration = self.ground_y - p[1]
    
            if penetration > -contact_tol:
                active_indices.append(i)
    
        if len(active_indices) == 0:
            return
    
        # moyenne des vitesses des contacts actifs
        v_mean = np.mean(v_contacts[active_indices], axis=0)
        
        # on impose environ v_contact = 0
        self.root_velocity -= v_mean
    
        # sécurité : ne pas aspirer vers le sol
        if self.root_velocity[1] < 0:
            self.root_velocity[1] = 0.0

    def compute_contact_forces(self, t, dt, v_eps=0.05, fy_max_factor=2.0, contact_tol = 1e-2):  
        if len(self.contacts) == 0:
            return np.zeros(2), []

        p_now = self.get_contact_positions(t)
        p_prev = self.get_contact_positions(t - dt)
        v_contacts = (p_now - p_prev) / dt

        total_force = np.zeros(2)
        contact_infos = []

        for i, (p, v) in enumerate(zip(p_now, v_contacts)):
            Fx = 0.0
            Fy = 0.0
            active = False

            penetration = self.ground_y - p[1]


            if penetration > -contact_tol:
                active = True
                effective_penetration = max(penetration, 0.0)
            
                # Fy = self.k_ground * effective_penetration - self.c_ground * v[1]
                Fy = self.mass * self.gravity / len(self.contacts)
                if not self.contact_active[i]:
                    self.contact_active[i] = True
                    self.contact_anchors[i] = p[0]
            
                Fx_stat = -self.mu*Fy*np.sign(v[0])
                Fx_dyn = -self.mu * Fy * np.tanh(v[0] / v_eps)
               
                Fx = min(Fx_stat, Fx_dyn) 
               
                total_force += np.array([Fx, Fy])
            
            else:
                self.contact_active[i] = False
                self.contact_anchors[i] = None

            contact_infos.append({
                "position": p.copy(),
                "velocity": v.copy(),
                "force": np.array([Fx, Fy]),
                "active": active
            })

        return total_force, contact_infos

    def step(self, t, dt):
        force = np.zeros(2)
        torque = 0.0
    
        com = self.creature.get_center_of_mass(t)
        self.inertia = self.estimate_inertia()
    
        # poids
        weight = np.array([0.0, -self.mass * self.gravity])
        force += weight
    
        # contacts
        contact_force, contact_infos = self.compute_contact_forces(t, dt)
        force += contact_force
    
        # moments autour du COM
        for info in contact_infos:
            if info["active"]:
                r = info["position"] - com
                f = info["force"]
                torque += r[0] * f[1] - r[1] * f[0]
    
        # intégration semi-implicite
        trans_damping = .1
        rot_damping = 0.1
    
        # self.solve_sticking_contacts(t)

        # self.project_active_contact_velocities(t, dt)

        acc = (force - trans_damping * self.root_velocity) / self.mass
        self.root_velocity += acc * dt
        self.creature.root_position += self.root_velocity * dt
    
        alpha = (torque - rot_damping * self.root_angular_velocity) / self.inertia
        self.root_angular_velocity += alpha * dt
        self.creature.root_angle += self.root_angular_velocity * dt
    
        # correction anti-pénétration minimale
        p_contacts = self.get_contact_positions(t)
    
        if len(p_contacts) > 0:
            y_min = np.min(p_contacts[:, 1])
            if y_min < self.ground_y:
                self.creature.root_position[1] += self.ground_y - y_min
                if self.root_velocity[1] < 0:
                    self.root_velocity[1] = 0.0
    
        info = {
            "time": t,
            "root_position": self.creature.root_position.copy(),
            "root_velocity": self.root_velocity.copy(),
            "root_angle": self.creature.root_angle,
            "root_angular_velocity": self.root_angular_velocity,
            "force": force.copy(),
            "torque": torque,
            "contacts": contact_infos
        }
    
        self.history.append(info)
        return info   
     
    def place_on_ground(self, t=0.0, margin=0.0, contact_tol=1e-3, verbose=True):
        """
        Pose la créature sur le sol et fait un bilan statique initial
        des réactions de contact.
    
        Hypothèse :
        - les contacts actifs portent le poids total
        - réaction verticale répartie uniformément
        - pas de frottement initial
        """
    
        if len(self.contacts) == 0:
            return None
    
        # 1. Pose au sol
        p_contacts = self.get_contact_positions(t)
        y_min = np.min(p_contacts[:, 1])
    
        dy = self.ground_y - y_min + margin
        self.creature.root_position[1] += dy
    
        # 2. Recalcul après translation
        positions, _ = self.creature.compute_geometry(t)
        com = self.creature.get_center_of_mass(t)
    
        contact_infos = []
        active_indices = []
    
        for i, contact in enumerate(self.contacts):
            p0 = positions[contact.bar, 0]
            p1 = positions[contact.bar, 1]
            p = p0 + contact.s * (p1 - p0)
    
            penetration = self.ground_y - p[1]
            active = abs(p[1] - self.ground_y) <= contact_tol or penetration > 0
    
            if active:
                active_indices.append(i)
    
            contact_infos.append({
                "index": i,
                "name": contact.name,
                "position": p.copy(),
                "active": active,
                "force": np.zeros(2),
                "torque_com": 0.0
            })
    
        # 3. Répartition statique du poids
        total_weight = self.mass * self.gravity
        n_active = len(active_indices)
    
        if n_active > 0:
            normal_force = total_weight / n_active
    
            for i in active_indices:
                p = contact_infos[i]["position"]
                f = np.array([0.0, normal_force])
    
                r = p - com
                torque = r[0] * f[1] - r[1] * f[0]
    
                contact_infos[i]["force"] = f
                contact_infos[i]["torque_com"] = torque
    
        # 4. Bilan global
        total_contact_force = np.sum(
            [info["force"] for info in contact_infos],
            axis=0
        )
    
        weight = np.array([0.0, -total_weight])
        force_balance = weight + total_contact_force
    
        torque_balance = np.sum(
            [info["torque_com"] for info in contact_infos]
        )
    
        report = {
            "center_of_mass": com.copy(),
            "weight": weight.copy(),
            "total_contact_force": total_contact_force.copy(),
            "force_balance": force_balance.copy(),
            "torque_balance_com": torque_balance,
            "contacts": contact_infos,
            "n_active_contacts": n_active
        }
    
        if verbose:
            print("\n--- Static contact report ---")
            print(f"COM = {com}")
            print(f"Mass = {self.mass:.3f}")
            print(f"Weight = {weight}")
            print(f"Active contacts = {n_active}")
    
            for info in contact_infos:
                status = "ACTIVE" if info["active"] else "inactive"
                print(
                    f"{info['name']:>10s} | {status:8s} | "
                    f"p = {info['position']} | "
                    f"F = {info['force']} | "
                    f"M_COM = {info['torque_com']:.3f}"
                )
    
            print(f"Total contact force = {total_contact_force}")
            print(f"Force balance = {force_balance}")
            print(f"Torque balance around COM = {torque_balance:.3f}")
            print("-----------------------------\n")
    
        return report

    def simulate(self, t_final=5.0, dt=0.005, reset_history=True):
        if reset_history:
            self.history = []

        n_steps = int(t_final / dt)

        for k in range(n_steps):
            t = k * dt
            self.step(t, dt)

        return self.history

    def animate_simulation(self, interval=30, xlim=None, ylim=(-1, 3),
                       show_names=False, show_ground=True, show_com=True):
        """
        Anime la trajectoire simulée stockée dans self.history.
        Il faut appeler simulate() avant.
        """
    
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
            time_text.set_text("")
            for marker in contact_markers:
                marker.set_data([], [])

            com_circle.set_data([], [])
            com_cross.set_data([], [])
            
            return lines + texts + contact_markers + [com_circle, com_cross, time_text]
    
        def update(frame):
            h = self.history[frame]
    
            # On remet la créature dans l'état sauvegardé
            self.creature.root_position = h["root_position"].copy()
            self.creature.root_angle = h["root_angle"]
            t = h["time"]
    
            positions, _ = self.creature.compute_geometry(t)
            if show_com:
                com = self.creature.get_center_of_mass(t)
                com_circle.set_data([com[0]], [com[1]])
                com_cross.set_data([com[0]], [com[1]])
                
            for i, line in enumerate(lines):
                p0 = positions[i, 0]
                p1 = positions[i, 1]
                line.set_data([p0[0], p1[0]], [p0[1], p1[1]])
    
                if show_names:
                    pmid = 0.5 * (p0 + p1)
                    texts[i].set_position((pmid[0], pmid[1]))

            for i, contact in enumerate(self.contacts):

                p0 = positions[contact.bar, 0]
                p1 = positions[contact.bar, 1]
            
                p = p0 + contact.s * (p1 - p0)
            
                contact_markers[i].set_data([p[0]], [p[1]])
            
                # état du contact
                active = h["contacts"][i]["active"]
            
                if active:
                    contact_markers[i].set_color("red")
                else:
                    contact_markers[i].set_color("blue")    
            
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





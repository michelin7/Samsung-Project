import joblib
import matplotlib
import numpy as np
import pandas as pd
from tkinter import * 
import matplotlib.pyplot as plt 
from tkinter.ttk import Combobox
from tkinter import scrolledtext
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg 

class Samsung_App:
    def __init__(self):
        self.data = pd.read_csv("val_data_for_app.csv")
    
    def player_vizualize(self, labels, stats, index, pred, pos):
        angles=np.linspace(0, 2*np.pi, len(labels), endpoint=False)
        stats=np.concatenate((stats,[stats[0]]))
        angles=np.concatenate((angles,[angles[0]]))
        name = [self.data.loc[index,"Name"]]
    
        fig = plt.figure(figsize=(6,5), dpi=100)
        ax = fig.add_subplot(111, polar=True)
        ax.plot(angles, stats, 'o-', linewidth=2)
        ax.fill(angles, stats, alpha=0.25)
        ax.set_thetagrids(angles * 180/np.pi, labels)
        ax.set_title(str(name[0]) + ' was identified as ' + str(pred[0]) + ' ' + pos)

    def clicked(self):      
        name = self.combo.get()
        index = self.lst.index(name)
        data_to_pred = self.data.iloc[index]
        position = data_to_pred['Position']
        gk_ = {'GK'}
        def_ = {'LWB', 'RWB', 'LB', 'LCB', 'CB', 'RCB', 'RB'} 
        for_ = {'ST', 'LS', 'RS', 'LW', 'LF', 'CF', 'RF', 'RW'}

        if position in gk_:
            labels = np.array(['GKDiving', 'GKHandling', 'GKKicking', 'GKPositioning', 'GKReflexes'])
            filename = 'mod_gk.sav'
        elif position in def_:
            labels = np.array(['Aggression', 'Interceptions', 'BallControl', 'Jumping', 'Marking', 'StandingTackle', 'SlidingTackle'])
            filename = 'mod_def.sav'
        elif position in for_:
            labels = np.array(['Finishing', 'HeadingAccuracy', 'Dribbling', 'SprintSpeed', 'ShotPower', 'LongShots', 'Penalties'])
            filename = 'mod_for.sav'
        else:
            labels = np.array(['ShortPassing', 'LongPassing', 'Dribbling', 'SprintSpeed', 'Vision', 'Stamina', 'Crossing'])
            filename = 'mod_mid.sav'

        loaded_model = joblib.load(filename)
        data_to_pred = self.data.iloc[index]
        data_to_pred = data_to_pred[['Weak Foot',	'Skill Moves',	'Crossing',	'Finishing',	'HeadingAccuracy',
                          'ShortPassing',	'Volleys',	'Dribbling',	'Curve',	'FKAccuracy',	'LongPassing', 'BallControl', 'Acceleration',
                          'SprintSpeed', 'Agility', 'Reactions', 'Balance', 'ShotPower', 'Jumping', 'Stamina', 'Strength', 'LongShots',
                          'Aggression', 'Interceptions', 'Positioning', 'Vision', 'Penalties', 'Composure', 'Marking', 'StandingTackle',
                          'SlidingTackle', 'GKDiving', 'GKHandling', 'GKKicking', 'GKPositioning', 'GKReflexes']]
        predict = loaded_model.predict([data_to_pred])
        stats = self.data.loc[index,labels].values
        
        self.player_vizualize(labels, stats, index, predict, position)
    
    def main(self):
        matplotlib.use('Qt5Agg')
        window = Tk()  
        window.title("Samsung App")  
        window.geometry('550x150')
        window.resizable(width = False, height = False) 
        lbl = Label(window, text = "Выберите индекс игрока")  
        lbl.grid(column = 0, row = 0)
        values = self.data['Name']
        
        self.lst = []
        for value in values:
            self.lst.append(value)
            
        self.combo = Combobox(window, values = self.lst, state = 'readonly')  
        self.combo.current(0)  
        self.combo.grid(column = 1, row = 0)
        btn = Button(window, text="Проанализировать игрока!", bg='#856ff8', command = self.clicked)
        btn.place(relx = .5, rely = .5, anchor="c", height = 40, width = 180, bordermode = OUTSIDE)
        window.mainloop()

if __name__ == "__main__":
    App = Samsung_App()
    App.main()
import random
import numpy as np
import matplotlib.pyplot as plt

pos=(0,0)   #start
r=0         #reward
gamma=0.95   #discount factor
alpha=0.1   #learning rate
epsilon=1 #exploration rate
hands=2000 #number of games to play for training
win=0 #win counter
lose=0 #lose counter
max_steps=0 #counter for games that hit step limit
wins_time=[] #list to track wins over time for plotting
reward_list=[] #list to track rewards over time for plotting

def plot(variable,title,x_label,y_label):
    fig, ax = plt.subplots()             # Create a figure containing a single Axes.
    ax.plot(variable)
    ax.set_title(title)          # Add a title to the Axes
    ax.set_xlabel(x_label)                   # Add an x-label to the axes.
    ax.set_ylabel(y_label)                   # Add a y
    plt.show()

q_table=np.zeros((4,4,4)) #Q-table with dimensions (x,y,action)

def update_q_table(pos,action,reward,new_pos):
    best_future_q=np.max(q_table[new_pos[0],new_pos[1],:])
    action_idx=["w","a","s","d"].index(action)
    q_table[pos[0],pos[1],action_idx] = (1-alpha)*q_table[pos[0],pos[1],action_idx] + alpha*(reward + gamma*best_future_q)
    return q_table


def get_move(pos,epsilon):
    if random.random() < epsilon:
        move=random.choice(["w","a","s","d"])
    else:
        #look up best move from Q-table
        action_idx = np.argmax(q_table[pos[0],pos[1],:])
        move = ["w","a","s","d"][action_idx]
    if move == "w" and pos[1]-1>=0:
        pos = (pos[0], pos[1]-1)
    elif move == "s" and pos[1]+1<4:
        pos = (pos[0], pos[1]+1)
    elif move == "a" and pos[0]-1>=0:
        pos = (pos[0]-1, pos[1])
    elif move == "d" and pos[0]+1<4:
        pos = (pos[0]+1, pos[1])
    return pos,move

#main loop
for i in range(hands):
    r=0
    pos=(0,0) #reset position for new game
    game=True
    steps=0
    while game and steps<50: #limit steps to prevent infinite loops
        steps+=1
        if steps==50:
            max_steps+=1
            wins_time.append(0) #track max step hits as losses
        old_pos=pos
        pos,action=get_move(pos,epsilon)
        r-=1
        if pos == (2,2):
            win+=1
            wins_time.append(1)
            r+=10 #reward for reaching the goal
            game = False
        elif pos == (0,2):
            wins_time.append(0)
            lose+=1
            r-=50 #negative reward for the hazard
            game = False
    reward_list.append(r)
    q_table=update_q_table(old_pos,action,r,pos)
    epsilon=epsilon*0.997 #decay exploration rate

print("Win rate:", win/hands)
print("Lose rate:", lose/hands)
print("Max steps hit rate:", max_steps/hands)
print("Final Q-table:")
print(q_table)


plot(wins_time,'Win/Lose Over Time','Game Number','Win (1) / Lose (0)')
plot(reward_list,'Rewards Over Time','Game Number','Reward')

win=0 #win counter
lose=0 #lose counter
max_steps=0 #counter for games that hit step limit
wins_time=[]
reward_list=[]
min_steps=[]
steps_taken=[]

for i in range(hands):
    x_coordinate = random.randint(0,3)
    y_coordinate = random.randint(0,3)
    optimal_steps = abs(x_coordinate-2)+abs(y_coordinate-2)
    min_steps.append(optimal_steps)
    pos=(x_coordinate,y_coordinate)
    game=True
    steps=0
    r=0

    while game and steps<50: #limit steps to prevent infinite loops
        steps+=1
        if steps==50:
            max_steps+=1
            wins_time.append(0) #track max step hits as losses

        old_pos=pos
        pos,action=get_move(pos,0)#epsilon is 0
        r-=1
        if pos == (2,2):
            win+=1
            wins_time.append(1)
            r+=10
            game = False
        elif pos == (0,2):
            wins_time.append(0)
            lose+=1
            r-=10
            game = False
    steps_taken.append(steps)
    reward_list.append(r)
lose += max_steps

extra_steps = [abs(a - b) for a, b in zip(min_steps, steps_taken)]
sum_extra_steps = sum(extra_steps)

plot(wins_time,'Win/Lose Over Time','Game Number','Win (1) / Lose (0)')
plot(reward_list,'Rewards Over Time','Game Number','Reward')
plot(extra_steps,"Extra Steps Taken Over Time","Game number","Extra Steps")


print("Win rate:", win/hands)
print("Lose rate:", lose/hands)
print("Max steps hit rate:", max_steps/hands)
print("Average extra steps taken:", sum_extra_steps/hands)
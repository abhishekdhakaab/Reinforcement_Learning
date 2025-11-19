import numpy as np

up = 0
right = 1
down =2 
left =3

ACTION_NAMES = {
    up: "↑",
    right: "→",
    down: "↓",
    left: "←"
}



class MazeEnv:
    def __init__(self):
        self.grid = [
            list("S...#."),
            list(".##.L."),
            list(".#...#"),
            list("..#..."),
            list(".G.#L."),
            list("..#...")
        ]
        self.rows = len(self.grid)
        self.cols = len(self.grid[0])

        self.walls = set()
        self.lava = set()
        self.goal_state = None
        self.start_state = None

        for r in range(self.rows):
            for c in range(self.cols):
                cell = self.grid[r][c]
                if cell=='#':
                    self.walls.add((r,c))
                elif cell=='L':
                    self.lava.add((r,c))
                elif cell=='G':
                    self.goal_state = (r,c)
                elif cell== "S":
                    self.start_state = (r,c)
        assert self.start_state is not None, "Start state must exist"
        assert self.goal_state is not None, "Goal state much exist"
        self.state = None
        self.max_steps = 200
        self.steps = 0

    def reset(self):
        self.state = self.start_state
        self.steps = 0
        return self.state

    def in_bound(self,r,c):
        return 0<=r< self.rows and 0 <= c<self.cols

    def step(self,action):
        r,c = self.state
        nr,nc = r,c

        if action==up:
            nr = r-1
        elif action == down:
            nr = r+1
        elif action == left:
            nc = c-1
        elif action ==right:
            nc = c+1
        else :
            raise ValueError("invalid action")
        
        if not self.in_bound(nr,nc) or (nr,nc) in self.walls:
            nr,nc = r,c
        
        self.state = (nr,nc)

        self.steps +=1
        
        if self.state in self.lava:
            reward = -10.0
            done = True
        elif self.state == self.goal_state:
            reward = +10.0
            done = True
        else :
            reward = -1.0
            done = False
        if self.steps >= self.max_steps:
            done = True
        
        return self.state, reward, done, {}

    def get_all_states(self):
        states =[]
        for r in range(self.rows):
            for c in range(self.cols):
                if (r,c) not in self.walls:
                    states.append((r,c))
        return states

    def get_action_space(self):
        return [up,right,down,left]
    
    def render(self,path = None):
        path_set = set(path) if path is not None else set()
        for r in range(self.rows):
            row_str =[]
            for c in range(self.cols):
                cell = self.grid[r][c]
                if (r,c) == self.state:
                    row_str.append("A")
                elif (r,c) in path_set and cell not in ["S","G","L"]:
                    row_str.append("*")
                else:
                    row_str.append(cell)
            print(" ".join(row_str))
        print()

def policy_evaluation(env, policy, gamma = 0.99, theta =1e-6):

        V = {s:0.0 for s in env.get_all_states()} ## return everythig other than wall
        while True:
            delta = 0.0
            for s in env.get_all_states():
                if s==env.goal_state or s in env.lava:
                    continue
                v_old = V[s]
                new_v = 0.0
                for a_idx, a in enumerate(env.get_action_space()):
                    prob = policy[s][a_idx]

                    old_state = env.state
                    env.state = s
                    next_state , reward , done , _ = env.step(a)
                    env.state = old_state
                    new_v +=prob*(reward+gamma*V[next_state])
                V[s]= new_v
                delta = max(delta, abs(v_old-new_v))
            
            if delta < theta:
                break
        return V


def greedy_policy_improvement(env,V, gamma = 0.99):
    policy = {}
    actions = env.get_action_space()

    for s in env.get_all_states():
        if s==env.goal_state or s in env.lava:
            policy[s] = np.ones(len(actions))/len(actions)
            continue
        
        q_values = []
        for a in actions :
            old_state = env.state
            env.state = s
            next_state , reward ,done ,_ = env.step(a)
            env.state = old_state

            q = reward + gamma*V[next_state]
            q_values.append(q)
        q_values = np.array(q_values)
        max_q = np.max(q_values)
        greedy_actions = (q_values == max_q)
        num_greedy = np.sum(greedy_actions)
        
        probs = np.zeros_like(q_values, dtype=float)
        probs[greedy_actions] = 1.0/num_greedy

        policy[s] = probs 
    return policy 

# policy iteration 

def create_random_policy(env):
    actions = env.get_action_space()
    nA = len(actions)
    policy = {}
    for s in env.get_all_states():
        policy[s] = np.ones(nA)/nA ## so intially all action have same probability 
    return policy 

def policies_equal(pi1,pi2,tol=1e-8):
    for s in pi1.keys():
        if s not in pi2:
            return False
        if not np.allclose(pi1[s],pi2[s],atol=tol):
            return False
    return True

def policy_iteration(env, gamma = 0.99, theta = 1e-6, max_iterations = 100):
    policy = create_random_policy(env)
    for i in range(max_iterations):
        V = policy_evaluation(env,policy,gamma = gamma, theta = theta)
        new_policy = greedy_policy_improvement(env,V, gamma = gamma)

        if policies_equal(policy, new_policy):
            print(f"no change")
            break
        policy = new_policy 
    return policy , V


def print_value_function(env, V):
    print("state valyes (V):")
    for r in range(env.rows):
        row_vals = []
        for c in range(env.cols):
            if (r,c) in env.walls:
                row_vals.append(" ### ")
            else : 
                v = V[(r,c)]
                row_vals.append(f"{v:6.2f}")
        print(" ".join(row_vals))
    print()

def print_policy(env, policy):
    print("Policy (greedy actions):")
    for r in range(env.rows):
        row = []
        for c in range(env.cols):
            s = (r, c)
            if s in env.walls:
                row.append(" # ")
            elif s in env.lava:
                row.append(" L ")
            elif s == env.goal_state:
                row.append(" G ")
            elif s == env.start_state:
                # show best action from start
                probs = policy[s]
                a = np.argmax(probs)
                row.append(ACTION_NAMES[a])
            else:
                probs = policy[s]
                a = np.argmax(probs)
                row.append(ACTION_NAMES[a])
        print(" ".join(row))
    print()


def run_episode(env, policy, gamma = 0.99, render = False):
    state = env.reset()
    done = False
    total_return = 0.0
    t = 0
    path = [state]

    while not done:
        if render:
            env.render(path = path)
        probs = policy[state]
        action  = np.argmax(probs)
        next_state, reward, done , _ = env.step(action)
        total_return += (gamma*t)*reward
        t+=1
        state = next_state
        path.append(state)

        if t > 5:
            break

    if render : 
        print('final path')
        env.render(path=path)
        print('total discount return :',total_return)

    return total_return, path 


if __name__ == "__main__":
    env = MazeEnv()
    print('Intial Maze')
    env.reset()
    env.render()

    optimal_policy, optimal_V = policy_iteration(env, gamma =0.99)
    
    print_value_function(env,optimal_V)
    print_policy(env, optimal_policy)

    print('Simulating one episode ')
    ret, path = run_episode(env, optimal_policy, gamma = 0.99, render = True)
    print('One Episode over')







        



    


                
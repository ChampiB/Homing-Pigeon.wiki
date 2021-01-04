# Getting Started

-------------------

This page describes the basics of the Homing Pigeon framework and should allows you to build your first generative model.

## Environment

-------------------

Homing Pigeon provides built-in environments for agents to play in. The one used in this get started emulates a rat in a maze, the rat's goal being to find the maze exit. This environment can be created as follows:

```
auto env = std::make_unique<MazeEnv>("../examples/mazes/1.maze");
```

The maze file describes the maze's contingencies as well as the agent initial position and the postion of the exit. More details about the maze file format is available [here](https://github.com/ChampiB/Homing-Pigeon/blob/main/examples/mazes/maze_format.md).

## Model Creation

-------------------

In Homing Pigeon, model creation is a two steps process:
- create the model's parameters;
- create the various factors.

Since the project uses the [Eigen library](https://eigen.tuxfamily.org/), the parameters must be stored in a MatrixXd (i.e. Eigen's matrix type). Such matrix can be created as follows:

```
MatrixXd U0 = MatrixXd::Constant(env->actions(), 1, 1.0 / env->actions());
```

Also, if you are using one of the environment provided by the framework, it might provides useful matrices describing the generation of the data, e.g. likelook matrix (A) and transitions matrices (B):

```
MatrixXd A  = env->A();
std::vector<MatrixXd> B = env->B();
MatrixXd D0 = env->D();
```

Once the parameters are created, you need to create the various factors of the model. For example:

```
VarNode *a0 = Categorical::create(U0);
VarNode *s0 = Categorical::create(D0);
```

will create two categorical distributions with parameter vectors U0 and D0. Creating a transition factor can be done as follows:

```
VarNode *o0 = Transition::create(s0, A);
o0->setType(VarNodeType::OBSERVED);
o0->setName("o0");
```

where we also told Homing Pigeon that o0 is an observed random variable named "o0". Finally, one can create transition depending on the action performed (i.e. an active transition) as follows:

```
VarNode *s1 = ActiveTransition::create(s0, a0, B);
VarNode *o1 = Transition::create(s1, A);
o1->setName("o1");
o1->setType(VarNodeType::OBSERVED);
```

where we also create a new observed random variable called "o1". Once the generative model has been fully defined, you can access the Forney factor graph using the following function:

```
std::shared_ptr<FactorGraph> fg = FactorGraph::current();
```

To enable planning using tree search, you must then specify the tree's root, i.e. the node from which the tree will be created:

```
fg->setTreeRoot(s1);
```

If your generative model contains observed variable, then you must provides an evidence file:

```
fg->loadEvidence(env->observations(), "../examples/evidences/1.evi");
```

The format of evidences files is explained [here](https://github.com/ChampiB/Homing-Pigeon/blob/main/examples/evidences/evidence_format.md). Lastly, you need to provide prior preferences over future states and observations to guide the tree search. This can be done as follows:

```
# Uninformative prior over states
MatrixXd D_tilde = MatrixXd::Constant(env->states(),  1, 1.0 / env->states());

# Informative prior over observations
MatrixXd E_tilde(env->observations(),  1);
for (int i = 0; i < env->observations(); ++i) {
    E_tilde(i, 0) = (env->observations() - i);
}
E_tilde = AlgoVMP::softmax(E_tilde);
```

Those prior preferences define which states and observations are pleasant or unpleasant for the agent, i.e. states and observation with high probability are pleasant (and low probability are unpleasant).

## Run a simulation

-------------------

Active inference agents are generally emulated as an infinite loop called the action perception cycle. This cycle contains 4 steps:
- get an observation from the environment;
- perform inference of the latent variables;
- select the next action to perform;
- execute the action to get the next observation (and start again).

Since planning in Homing Pigeon is tree search based, the action selection process is a 5 steps process:
- select the next node to be expanded;
- perform the expansion of the selected node;
- perform inference of the newly expanded nodes;
- evaluate the quality of the newly expanded hidden state (using prior preferences);
- backpropagate the information upward in the tree.

Thus, the classical way to emulate an active inference agent in Homing Pigeon is the following:

```
env->print();
for (int i = 0; i < 20; ++i) { // Action perception cycle
    AlgoVMP::inference(fg->getNodes());
    auto algoTree = std::make_unique<AlgoTree>(env->actions(), D_tilde, E_tilde);
    for (int j = 0; j < 100; ++j) { // Planning
        VarNode *n = algoTree->nodeSelection(fg);
        algoTree->expansion(n, A, B);
        AlgoVMP::inference(algoTree->lastExpansionNodes());
        algoTree->evaluation();
        algoTree->backpropagation(n, fg->treeRoot());
    }
    int a = algoTree->actionSelection(fg->treeRoot());
    int o = env->execute(a);
    fg->integrate(a, fg->oneHot(env->observations(), o), A, B);
    env->print();
}
```

The entire code sample described in this page can be found [here](https://github.com/ChampiB/Homing-Pigeon/blob/main/examples/maze_navigation.cpp).
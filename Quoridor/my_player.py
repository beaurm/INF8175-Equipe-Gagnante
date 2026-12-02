import time
from collections import deque

from player_quoridor import PlayerQuoridor
from seahorse.game.action import Action
from seahorse.game.stateless_action import StatelessAction
from game_state_quoridor import GameStateQuoridor
from actions_quoridor import Orientation
from seahorse.utils.custom_exceptions import MethodNotImplementedError


class TimeUp(Exception):
    """Signal that an unfinished search iteration must be abandoned."""


class MyPlayer(PlayerQuoridor):
    """Quoridor agent using time-bounded adversarial search.

    Implementation notes:
        - Minimax anticipates the opponent's replies; alpha-beta pruning
          avoids branches that cannot improve the current decision.
        - Wall candidates are restricted to the opponent's shortest path
          and ranked by their net distance gain to reduce branching.
        - Iterative deepening adapts search depth to the available time.
        - The heuristic balances progress, wall conservation and tempo.
        - Recent pawn positions discourage repeated moves at the root.

    Attributes:
        piece_type (str): Piece type inherited from PlayerQuoridor.
        _deadline (float | None): Absolute search deadline, or None when
            deadline checks are disabled.
        _recent_positions (deque): Bounded history of our pawn positions.
    """

    # Search and repetition parameters balance tactical coverage and cost.
    MAX_WALL_CANDIDATES = 6      # Maximum number of retained wall placements per node.
    REPEAT_PENALTY = 1.5         # Penalty applied to revisits at the root only.
    HISTORY_LENGTH = 6          # Maximum number of previous pawn positions.
    MIN_WALL_GAIN = 2            # Minimum improvement in relative distance.
    URGENT_OPPONENT_DIST = 1     # Relax the gain threshold to 1 near an opponent win.

    def __init__(self, piece_type: str, goal_row: int = 0, name: str = "bob", *args, **kwargs) -> None:
        """Initialize the player and its persistent search bookkeeping.

        The bounded deque automatically discards the oldest position when
        full, keeping repetition detection inexpensive and history finite.
        """
        super().__init__(piece_type, goal_row, name)
        self._deadline = None
        self._recent_positions = deque(maxlen=self.HISTORY_LENGTH)

    def _path_walls(self, state: GameStateQuoridor, player) -> list:
        """Generate wall slots intersecting one shortest path to the goal.

        Use breadth-first search (BFS) on the unweighted movement graph.
        A parent map doubles as the visited set and allows reconstruction
        of the first shortest path found to the player's goal row.

        Unlike a fixed window around the opponent, this approach can find
        useful wall placements farther along the path. A wall that leaves
        this path intact cannot increase its length in this graph. However,
        intersecting the path does not guarantee an increase: alternative
        shortest paths may exist. Legality and actual gain are checked later.

        Args:
            state: Current game state.
            player: Player whose path to the goal is considered.

        Returns:
            A list of distinct candidate wall slots, not necessarily legal.
        """
        start = state.rep.pawn_positions[player.get_id()]
        goal_row = player.get_goal_row()
        # Record predecessors and mark discovered positions in the same map.
        parent = {start: None}
        queue = deque([start])
        end = None
        # FIFO exploration ensures the first reached goal has minimum distance.
        while queue:
            position = queue.popleft()
            if position[0] == goal_row:
                end = position
                break
            for neighbour in state._reachable_neighbours(position):
                if neighbour not in parent:
                    parent[neighbour] = position
                    queue.append(neighbour)

        # Walk backward along the chosen path and collect unique wall slots
        # that could block its successive edges.
        walls = []
        while end is not None and parent[end] is not None:
            for wall in state._candidate_blocking_walls(parent[end], end):
                if wall not in walls:
                    walls.append(wall)
            end = parent[end]
        return walls

    def _filtered_actions(self, state: GameStateQuoridor) -> list:
        """Reduce the branching factor while retaining all legal pawn moves.

        Wall selection is performed from the active player's perspective,
        whether the search is currently at a MAX or a MIN node. For a wall,
        define the gain as the change in (opponent_distance - own_distance)
        after placement. This penalizes walls that also delay their owner.

        Only legal walls intersecting the opponent's chosen shortest path
        and meeting the minimum gain are scored. Retain at most six walls
        with the highest gain to limit the cost of recursive search.

        Args:
            state: Game state from which to generate actions.

        Returns:
            All legal pawn moves followed by the selected wall actions.

        Note:
            This selective search may exclude strategically useful walls
            with little immediate gain; it is not exact alpha-beta pruning.
        """
        active = state.active_player
        other = state._opponent(active)

        active_dist = state._shortest_path(active)
        other_dist = state._shortest_path(other)
        baseline = other_dist - active_dist

        # Normally require a net gain of at least two to conserve walls.
        # Relax the threshold to one if the opponent is near the goal, so
        # potentially useful defensive walls are less likely to be excluded.
        # The remaining path, legality and top-six filters still apply.
        min_gain = 1 if other_dist <= self.URGENT_OPPONENT_DIST else self.MIN_WALL_GAIN

        # Do not prune pawn movements: they may be needed for escape or defense.
        actions = list(state._legal_moves())

        scored_walls = []
        for wall in self._path_walls(state, other):
            # Reject placements that violate the game's wall constraints.
            if not state._is_wall_legal(wall):
                continue

            action = StatelessAction({
                "type": "vertical" if wall.orientation == Orientation.VERTICAL else "horizontal",
                "destination": (wall.row, wall.col),
            })

            # Simulate placement and compare relative distances before and after.
            temp_state = state.apply_action(action)
            new_metric = temp_state._shortest_path(other) - temp_state._shortest_path(active)
            if new_metric - baseline >= min_gain:
                scored_walls.append((new_metric, action))

        # The baseline is fixed at this node, so sorting by the new metric
        # is equivalent to sorting by net gain.
        scored_walls.sort(key=lambda pair: pair[0], reverse=True)
        actions.extend(action for _, action in scored_walls[:self.MAX_WALL_CANDIDATES])

        return actions

    def _ordered_children(self, state: GameStateQuoridor, actions: list, maximizing: bool) -> list:
        """Build and order successor states to improve alpha-beta pruning.

        MAX explores high heuristic values first; MIN explores low values
        first. Good ordering can tighten alpha and beta sooner, allowing
        more cutoffs. Construct each child once here and reuse its state
        during the recursive search instead of applying the action again.

        Args:
            state: Parent game state.
            actions: Candidate actions to order.
            maximizing: True for MAX, False for MIN.

        Returns:
            Ordered (action, child_state) pairs.
        """
        children = [(action, state.apply_action(action)) for action in actions]
        children.sort(key=lambda pair: self.evaluate_heuristic(pair[1]), reverse=maximizing)
        return children

    def _time_budget(self, remaining_time, step=0):
        """Estimate the time available for the current decision, in seconds.

        Assume approximately 60 moves per player and use the number of
        half-moves already played to update the estimate. Keep the estimate
        at least 15 to avoid spending too much time on a single late move.
        Cap the normal budget at 25 seconds; use 0.3 seconds in time trouble.

        Args:
            remaining_time: Time left on our game clock, in seconds.
            step: Number of half-moves already played in the game.

        Returns:
            The nominal search budget in seconds, not a hard time guarantee.
        """
        moves_left = max(15, 60 - step // 2)
        if remaining_time < 30:
            return 0.3
        return min(remaining_time / moves_left, 25.0)

    def compute_action(self, current_state: GameStateQuoridor, remaining_time: float = 15*60, **kwargs) -> Action:
        """Select an action by iterative-deepening minimax.

        Search depth increases from one to an adaptive maximum (6 normally,
        8 when few walls and candidate actions remain). A completed depth
        provides a fallback action if the next iteration is interrupted.
        Prefer the previous iteration's best action to improve pruning.

        Apply the repetition penalty only to root pawn moves that revisit
        a stored position, leaving recursive heuristic values unchanged.

        Args:
            current_state: Current game state.
            remaining_time: Remaining game time in seconds (default: 900).
            **kwargs: Additional arguments supplied by the game framework.

        Returns:
            Best action from the last fully completed search iteration.

        Raises:
            RuntimeError: If there is no candidate action.

        Note:
            Root action generation occurs before the deadline is set and
            depth one is exempt from deadline checks. The budget therefore
            cannot guarantee a strict bound on total decision time.
        """
        my_id = self.get_id()
        actions = tuple(self._filtered_actions(current_state))

        if not actions:
            raise RuntimeError("No legal action available.")

        # A smaller branching factor permits deeper endgame search.
        opponent_id = current_state._opponent(self).get_id()
        walls_left = current_state.rep.remaining_walls[my_id] + current_state.rep.remaining_walls[opponent_id]
        max_depth = 8 if walls_left <= 3 and len(actions) <= 6 else 6

        start = time.time()
        deadline = start + self._time_budget(remaining_time, current_state.get_step())
        current_position = tuple(current_state.rep.pawn_positions[my_id])

        # Initialize a legal fallback even if every action scores -infinity.
        ordered = self._ordered_children(current_state, actions, True)
        best_action = ordered[0][0]

        for depth in range(1, max_depth + 1):
            # Disable the deadline for the first iteration to obtain a move.
            self._deadline = None if depth == 1 else deadline
            depth_best_action, depth_best_value = None, float("-inf")
            alpha, beta = float("-inf"), float("inf")

            try:
                for action, child_state in ordered:
                    value = self.minimax(child_state, depth - 1, alpha, beta, maximizing=False)

                    # Penalize revisiting a square, but not wall placements
                    # (which leave the pawn on its current square).
                    child_position = tuple(child_state.rep.pawn_positions[my_id])
                    if child_position != current_position and child_position in self._recent_positions:
                        value -= self.REPEAT_PENALTY

                    # Accept the first evaluated action even in a forced-loss
                    # position where all returned values may be -infinity.
                    if value > depth_best_value or depth_best_action is None:
                        depth_best_value = value
                        depth_best_action = action
                    alpha = max(alpha, depth_best_value)
            except TimeUp:
                # Discard the incomplete iteration and retain the last result.
                break

            best_action = depth_best_action
            # Promote the previous best action to the front for the next depth.
            ordered.sort(key=lambda pair: pair[0] is not best_action)

            if depth_best_value in (float("inf"), float("-inf")):
                break  # Terminal outcome found in the selectively searched tree.
            if time.time() >= deadline:
                break

        self._deadline = None

        # Record the position before playing the selected action.
        self._recent_positions.append(current_position)
        return best_action

    def minimax(self, state: GameStateQuoridor, depth: int, alpha: float, beta: float, maximizing: bool) -> float:
        """Evaluate a game state recursively using minimax and alpha-beta.

        Scores are always expressed from our player's perspective. MAX
        chooses the highest value and MIN chooses the lowest. Terminal
        wins/losses dominate finite heuristic values. Non-terminal leaves
        are evaluated when the remaining search depth reaches zero.

        Args:
            state: State to evaluate.
            depth: Remaining search depth, measured in half-moves.
            alpha: Best lower bound established for MAX.
            beta: Best upper bound established for MIN.
            maximizing: Whether the current node belongs to MAX.

        Returns:
            Minimax value or an alpha-beta bound when a cutoff occurs.

        Raises:
            TimeUp: If the search deadline is reached at node entry.
        """
        if self._deadline is not None and time.time() > self._deadline:
            raise TimeUp()

        # Terminal states take precedence over the depth-limited heuristic.
        if state.is_done():
            return float("inf") if state.scores[self.get_id()] == 1.0 else float("-inf")

        if depth == 0:
            return self.evaluate_heuristic(state=state)
        actions = tuple(self._filtered_actions(state))

        # MAX: improve the lower bound and stop when MIN can reject this branch.
        if maximizing:
            best_val = float("-inf")
            for action, child_state in self._ordered_children(state, actions, True):
                value = self.minimax(child_state, depth - 1, alpha, beta, maximizing=False)
                if value > best_val:
                    best_val = value
                    alpha = max(alpha, best_val)
                if best_val >= beta:
                    break  # beta cutoff
            return best_val

        # MIN: improve the upper bound and stop when MAX can reject this branch.
        else:
            best_val = float("inf")
            for action, child_state in self._ordered_children(state, actions, False):
                value = self.minimax(child_state, depth - 1, alpha, beta, maximizing=True)
                if value < best_val:
                    best_val = value
                    beta = min(beta, best_val)
                if best_val <= alpha:
                    break  # alpha cutoff
            return best_val

    def evaluate_heuristic(self, state):
        """Estimate the desirability of a state from our player's perspective.

        For positions with walls remaining, combine three terms:
            0.9 * (opponent_distance - own_distance): favor progress toward
                our goal and delays to the opponent.
            1.0 * (own_walls - opponent_walls): preserve walls as a strategic
                resource. The previous weight of 0.25 encouraged spending
                walls too early, leaving the agent vulnerable late in games.
            +/- 0.5: account for the advantage of being the active player.

        When both wall stocks are empty, use a stronger race-based score.
        The distance comparison favors the player to move in case of a tie.
        This is a heuristic estimate, not an exact endgame solver (pawn
        interactions may affect the outcome).

        Args:
            state: Game state to evaluate.

        Returns:
            A numerical score; higher values favor our player.
        """
        opponent = state._opponent(self)
        my_id, opp_id = self.get_id(), opponent.get_id()
        my_dist = state._shortest_path(self)
        opp_dist = state._shortest_path(opponent)
        my_walls = state.rep.remaining_walls[my_id]
        opp_walls = state.rep.remaining_walls[opp_id]
        i_move = state.active_player.get_id() == my_id

        # No walls remain: estimate the winner using the remaining distances
        # and turn order. Prefer quicker estimated wins and slower losses.
        if my_walls == 0 and opp_walls == 0:
            i_win = my_dist <= opp_dist if i_move else my_dist < opp_dist
            return 100 - my_dist if i_win else -100 + opp_dist

        # The positive wall-stock difference rewards conserving our own walls.
        tempo = 0.5 if i_move else -0.5
        return 0.9 * (opp_dist - my_dist) + 1.0 * (my_walls - opp_walls) + tempo

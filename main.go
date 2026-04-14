package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"strings"

	"github.com/ollama/ollama/api"
)

func main() {
	client, err := api.ClientFromEnvironment()
	if err != nil {
		fmt.Printf("Error: %s\n", err.Error())
		return
	}

	scanner := bufio.NewScanner(os.Stdin)
	getUserMessage := func() (string, bool) {
		if !scanner.Scan() {
			return "", false
		}
		return scanner.Text(), true
	}
	tools := []ToolDefinition{BashDefinition}
	agent := NewAgent(client, getUserMessage, tools)
	err = agent.Run(context.TODO())
	if err != nil {
		fmt.Printf("Error: %s\n", err.Error())
	}
}

type Agent struct {
	client         *api.Client
	getUserMessage func() (string, bool)
	tools          []ToolDefinition
}

func NewAgent(
	client *api.Client,
	getUserMessage func() (string, bool),
	tools []ToolDefinition,
) *Agent {
	return &Agent{
		client:         client,
		getUserMessage: getUserMessage,
		tools:          tools,
	}
}

func (a *Agent) Run(ctx context.Context) error {
	conversation := []api.Message{}

	fmt.Println("Chat with Ollama (use 'ctrl-c' to quit)")

	readUserInput := true
	for {
		if readUserInput {
			fmt.Print("\x1b[94mYou\x1b[0m: ")
			userInput, ok := a.getUserMessage()
			if !ok {
				break
			}

			userMessage := api.Message{Role: "user", Content: userInput}
			conversation = append(conversation, userMessage)
		}

		message, err := a.runInference(ctx, conversation)
		if err != nil {
			return err
		}
		conversation = append(conversation, message.Message)

		toolCalls := message.Message.ToolCalls
		if len(toolCalls) == 0 {
			toolCalls = extractToolCallsFromContent(message.Message.Content)
		}

		if message.Message.Content != "" && len(toolCalls) == 0 {
			fmt.Printf("\x1b[93mOllama\x1b[0m: %s\n", message.Message.Content)
		}

		toolResults := []api.Message{}
		for _, toolCall := range toolCalls {
			toolResults = append(toolResults, a.executeTool(ctx, toolCall.ID, toolCall.Function.Name, toolCall.Function.Arguments))
		}

		if len(toolResults) == 0 {
			readUserInput = true
			continue
		}

		readUserInput = false
		conversation = append(conversation, toolResults...)
	}

	return nil
}

func (a *Agent) runInference(ctx context.Context, conversation []api.Message) (*api.ChatResponse, error) {
	stream := false
	req := &api.ChatRequest{
		Model:    "gemma4:e2b",
		Messages: conversation,
		Tools:    a.ollamaTools(),
		Stream:   &stream,
		Options: map[string]any{
			"num_predict": 1024,
		},
	}

	var response api.ChatResponse
	err := a.client.Chat(ctx, req, func(cr api.ChatResponse) error {
		response = cr
		response.Message.Content = strings.TrimSpace(cr.Message.Content)
		return nil
	})
	if err != nil {
		return nil, err
	}

	return &response, nil
}

func (a *Agent) ollamaTools() api.Tools {
	tools := make(api.Tools, 0, len(a.tools))
	for _, tool := range a.tools {
		tools = append(tools, api.Tool{
			Type: "function",
			Function: api.ToolFunction{
				Name:        tool.Name,
				Description: tool.Description,
				Parameters:  tool.Parameters,
			},
		})
	}

	return tools
}

func (a *Agent) executeTool(ctx context.Context, id, name string, input api.ToolCallFunctionArguments) api.Message {
	tool, ok := a.lookupTool(name)
	if !ok {
		return api.Message{
			Role:       "tool",
			ToolName:   name,
			ToolCallID: id,
			Content:    "tool not found",
		}
	}

	rawInput, err := json.Marshal(input)
	if err != nil {
		return api.Message{
			Role:       "tool",
			ToolName:   name,
			ToolCallID: id,
			Content:    fmt.Sprintf("tool error: %v", err),
		}
	}

	fmt.Printf("\x1b[92mtool\x1b[0m: %s(%s)\n", name, rawInput)

	response, err := tool.Function(ctx, rawInput)
	if err != nil {
		return api.Message{
			Role:       "tool",
			ToolName:   name,
			ToolCallID: id,
			Content:    err.Error(),
		}
	}

	return api.Message{
		Role:       "tool",
		ToolName:   name,
		ToolCallID: id,
		Content:    strings.TrimSpace(response),
	}
}

func (a *Agent) lookupTool(name string) (ToolDefinition, bool) {
	for _, tool := range a.tools {
		if tool.Name == name {
			return tool, true
		}
	}

	return ToolDefinition{}, false
}

type toolCallContent struct {
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

var jsonCodeBlockPattern = regexp.MustCompile("(?s)```(?:json)?\\s*(\\{.*?\\})\\s*```")

func extractToolCallsFromContent(content string) []api.ToolCall {
	payload := strings.TrimSpace(content)
	if payload == "" {
		return nil
	}

	matches := jsonCodeBlockPattern.FindStringSubmatch(payload)
	if len(matches) == 2 {
		payload = strings.TrimSpace(matches[1])
	}

	var parsed toolCallContent
	if err := json.Unmarshal([]byte(payload), &parsed); err != nil {
		return nil
	}
	if parsed.Name == "" {
		return nil
	}

	arguments := api.NewToolCallFunctionArguments()
	for key, value := range parsed.Arguments {
		arguments.Set(key, value)
	}

	return []api.ToolCall{
		{
			ID: "content-tool-call-0",
			Function: api.ToolCallFunction{
				Index:     0,
				Name:      parsed.Name,
				Arguments: arguments,
			},
		},
	}
}

type ToolDefinition struct {
	Name        string                     `json:"name"`
	Description string                     `json:"description"`
	Parameters  api.ToolFunctionParameters `json:"parameters"`
	Function    func(ctx context.Context, input json.RawMessage) (string, error)
}

var BashDefinition = ToolDefinition{
	Name:        "bash",
	Description: "Execute a bash command in the current working directory and return stdout and stderr.",
	Parameters:  bashInputSchema(),
	Function:    Bash,
}

type BashInput struct {
	Command string `json:"command"`
}

func bashInputSchema() api.ToolFunctionParameters {
	properties := api.NewToolPropertiesMap()
	properties.Set("command", api.ToolProperty{
		Type:        api.PropertyType{"string"},
		Description: "The bash command to run in the current working directory.",
	})

	return api.ToolFunctionParameters{
		Type:       "object",
		Required:   []string{"command"},
		Properties: properties,
	}
}

func Bash(ctx context.Context, input json.RawMessage) (string, error) {
	var bashInput BashInput
	if err := json.Unmarshal(input, &bashInput); err != nil {
		return "", err
	}

	command := strings.TrimSpace(bashInput.Command)
	if command == "" {
		return "", fmt.Errorf("command is required")
	}

	cmd := exec.CommandContext(ctx, "bash", "-lc", command)
	output, err := cmd.CombinedOutput()
	return string(output), err
}

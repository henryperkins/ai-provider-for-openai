<?php

declare(strict_types=1);

namespace WordPress\OpenAiAiProvider\Tests\Models;

use PHPUnit\Framework\TestCase;
use ReflectionMethod;
use WordPress\AiClient\Common\Exception\InvalidArgumentException;
use WordPress\AiClient\Messages\DTO\Message;
use WordPress\AiClient\Messages\DTO\MessagePart;
use WordPress\AiClient\Messages\Enums\MessageRoleEnum;
use WordPress\AiClient\Providers\DTO\ProviderMetadata;
use WordPress\AiClient\Providers\Enums\ProviderTypeEnum;
use WordPress\AiClient\Providers\Http\DTO\Response;
use WordPress\AiClient\Providers\Models\DTO\ModelConfig;
use WordPress\AiClient\Providers\Models\DTO\ModelMetadata;
use WordPress\AiClient\Providers\Models\Enums\CapabilityEnum;
use WordPress\AiClient\Results\DTO\GenerativeAiResult;
use WordPress\OpenAiAiProvider\Models\OpenAiTextGenerationModel;

/**
 * Tests for the OpenAI text generation model.
 *
 * @since 1.0.4
 */
class OpenAiTextGenerationModelTest extends TestCase
{
    /**
     * Tests that sampling options combined with an explicit non-`none` reasoning effort are rejected.
     *
     * Models like `gpt-5.2` and `gpt-5.4` support sampling options in their default
     * `reasoning.effort: 'none'` mode, so the options are advertised in the model metadata.
     * When a request explicitly enables reasoning, the OpenAI API would reject the sampling
     * parameters, so the invalid combination must be caught before the request is sent.
     *
     * @dataProvider conflictingSamplingConfigProvider
     *
     * @param array<string, mixed> $configData The model configuration data.
     * @param string $expectedParam The sampling parameter expected to be reported.
     */
    public function testSamplingParamsWithExplicitReasoningEffortAreRejected(
        array $configData,
        string $expectedParam
    ): void {
        $this->expectException(InvalidArgumentException::class);
        $this->expectExceptionMessageMatches(
            '/"' . preg_quote($expectedParam, '/') . '".*reasoning effort/'
        );

        $this->prepareParams($configData);
    }

    /**
     * Data provider for testSamplingParamsWithExplicitReasoningEffortAreRejected().
     *
     * @return array<string, array{array<string, mixed>, string}> Test cases.
     */
    public function conflictingSamplingConfigProvider(): array
    {
        return [
            'temperature with high effort' => [
                [
                    'temperature' => 0.7,
                    'customOptions' => ['reasoning' => ['effort' => 'high']],
                ],
                'temperature',
            ],
            'top_p with medium effort' => [
                [
                    'topP' => 0.9,
                    'customOptions' => ['reasoning' => ['effort' => 'medium']],
                ],
                'top_p',
            ],
            'top_logprobs custom option with low effort' => [
                [
                    'customOptions' => [
                        'top_logprobs' => 5,
                        'reasoning' => ['effort' => 'low'],
                    ],
                ],
                'top_logprobs',
            ],
        ];
    }

    /**
     * Tests that sampling options are allowed when the reasoning effort is explicitly `none`.
     */
    public function testSamplingParamsWithReasoningEffortNoneAreAllowed(): void
    {
        $params = $this->prepareParams([
            'temperature' => 0.7,
            'topP' => 0.9,
            'customOptions' => ['reasoning' => ['effort' => 'none']],
        ]);

        $this->assertSame(0.7, $params['temperature']);
        $this->assertSame(0.9, $params['top_p']);
        $this->assertSame(['effort' => 'none'], $params['reasoning']);
    }

    /**
     * Tests that sampling options are allowed when no reasoning effort is configured.
     */
    public function testSamplingParamsWithoutReasoningEffortAreAllowed(): void
    {
        $params = $this->prepareParams([
            'temperature' => 0.7,
        ]);

        $this->assertSame(0.7, $params['temperature']);
        $this->assertArrayNotHasKey('reasoning', $params);
    }

    /**
     * Tests that an explicit reasoning effort without sampling options is allowed.
     */
    public function testReasoningEffortWithoutSamplingParamsIsAllowed(): void
    {
        $params = $this->prepareParams([
            'customOptions' => ['reasoning' => ['effort' => 'high']],
        ]);

        $this->assertSame(['effort' => 'high'], $params['reasoning']);
        $this->assertArrayNotHasKey('temperature', $params);
        $this->assertArrayNotHasKey('top_p', $params);
    }

    // -------------------------------------------------------------------------
    // Logprobs request parameter tests
    // -------------------------------------------------------------------------

    /**
     * Tests that logprobs=true adds the required include entry to the request.
     */
    public function testLogprobsTrueAddsIncludeEntry(): void
    {
        $params = $this->prepareParams(['logprobs' => true]);

        $this->assertSame(['message.output_text.logprobs'], $params['include']);
        $this->assertArrayNotHasKey('top_logprobs', $params);
    }

    /**
     * Tests that topLogprobs implies the logprob include entry even when logprobs is not set.
     */
    public function testTopLogprobsAloneAddsIncludeEntry(): void
    {
        $params = $this->prepareParams(['topLogprobs' => 5]);

        $this->assertContains('message.output_text.logprobs', $params['include']);
        $this->assertSame(5, $params['top_logprobs']);
    }

    /**
     * Tests that the contradictory combination of logprobs=false with topLogprobs is rejected.
     *
     * topLogprobs controls the number of candidate tokens returned per position in the logprob
     * output. Requesting candidate counts while explicitly disabling logprob output is internally
     * inconsistent and is rejected with a clear error rather than silently producing no output.
     */
    public function testLogprobsFalseWithTopLogprobsIsRejected(): void
    {
        $this->expectException(InvalidArgumentException::class);
        $this->expectExceptionMessageMatches('/topLogprobs.*requires log probabilities/i');

        $this->prepareParams(['logprobs' => false, 'topLogprobs' => 5]);
    }

    /**
     * Tests that logprobs=true combined with a custom include entry merges both values.
     *
     * The Responses API supports multiple `include` entries simultaneously; the logprob
     * inclusion must not prevent callers from also requesting other valid inclusions such
     * as `reasoning.encrypted_content`.
     */
    public function testLogprobsTrueAndCustomIncludeAreMerged(): void
    {
        $params = $this->prepareParams([
            'logprobs' => true,
            'customOptions' => ['include' => ['reasoning.encrypted_content']],
        ]);

        $this->assertIsArray($params['include']);
        $this->assertContains('message.output_text.logprobs', $params['include']);
        $this->assertContains('reasoning.encrypted_content', $params['include']);
    }

    /**
     * Tests that an already-present `message.output_text.logprobs` custom include is not duplicated.
     */
    public function testLogprobsIncludeIsNotDuplicated(): void
    {
        $params = $this->prepareParams([
            'logprobs' => true,
            'customOptions' => ['include' => ['message.output_text.logprobs']],
        ]);

        $this->assertIsArray($params['include']);
        $this->assertCount(1, $params['include']);
        $this->assertSame(['message.output_text.logprobs'], $params['include']);
    }

    // -------------------------------------------------------------------------
    // Response parsing / logprobs preservation tests
    // -------------------------------------------------------------------------

    /**
     * Tests that log probabilities from output_text content items are accessible via additionalData.
     *
     * The raw `output` array is removed from additionalData to avoid redundancy, but any
     * logprob data inside it must not be silently discarded: callers that requested logprobs
     * must be able to retrieve the results.
     */
    public function testLogprobsArePreservedInAdditionalData(): void
    {
        $logprobsPayload = [
            'tokens'       => ['Hello', ' world'],
            'token_logprobs' => [-0.5, -1.2],
            'top_logprobs' => [
                [
                    ['token' => 'Hello', 'logprob' => -0.5, 'bytes' => [72, 101, 108, 108, 111]],
                    ['token' => 'Hi', 'logprob' => -1.8, 'bytes' => [72, 105]],
                ],
                [
                    ['token' => ' world', 'logprob' => -1.2, 'bytes' => [32, 119, 111, 114, 108, 100]],
                    ['token' => ' World', 'logprob' => -2.1, 'bytes' => [32, 87, 111, 114, 108, 100]],
                ],
            ],
        ];

        $responseBody = json_encode([
            'id'     => 'resp_test',
            'status' => 'completed',
            'output' => [
                [
                    'type'    => 'message',
                    'role'    => 'assistant',
                    'status'  => 'completed',
                    'content' => [
                        [
                            'type'     => 'output_text',
                            'text'     => 'Hello world',
                            'logprobs' => $logprobsPayload,
                        ],
                    ],
                ],
            ],
        ]);

        $result = $this->parseResponse((string) $responseBody);

        $additionalData = $result->getAdditionalData();
        $this->assertArrayHasKey('logprobs', $additionalData);
        $this->assertIsArray($additionalData['logprobs']);
        $this->assertCount(1, $additionalData['logprobs']);
        $this->assertSame($logprobsPayload, $additionalData['logprobs'][0]);
    }

    /**
     * Tests that log probabilities including nested top_logprobs are accessible via additionalData.
     */
    public function testTopLogprobsNestedDataIsPreserved(): void
    {
        $topLogprobs = [
            [
                ['token' => 'Hello', 'logprob' => -0.3, 'bytes' => [72, 101, 108, 108, 111]],
                ['token' => 'Hi', 'logprob' => -2, 'bytes' => [72, 105]],
            ],
        ];

        $logprobsPayload = [
            'tokens'         => ['Hello'],
            'token_logprobs' => [-0.3],
            'top_logprobs'   => $topLogprobs,
        ];

        $responseBody = json_encode([
            'id'     => 'resp_toplp',
            'status' => 'completed',
            'output' => [
                [
                    'type'    => 'message',
                    'role'    => 'assistant',
                    'status'  => 'completed',
                    'content' => [
                        [
                            'type'     => 'output_text',
                            'text'     => 'Hello',
                            'logprobs' => $logprobsPayload,
                        ],
                    ],
                ],
            ],
        ]);

        $result = $this->parseResponse((string) $responseBody);

        $additionalData = $result->getAdditionalData();
        $this->assertArrayHasKey('logprobs', $additionalData);
        $this->assertIsArray($additionalData['logprobs'][0]['top_logprobs'] ?? null);
        $this->assertSame($topLogprobs, $additionalData['logprobs'][0]['top_logprobs']);
    }

    /**
     * Tests that responses without logprobs do not add a logprobs key to additionalData.
     */
    public function testResponseWithoutLogprobsHasNoLogprobsKey(): void
    {
        $responseBody = json_encode([
            'id'     => 'resp_nolp',
            'status' => 'completed',
            'output' => [
                [
                    'type'    => 'message',
                    'role'    => 'assistant',
                    'status'  => 'completed',
                    'content' => [
                        [
                            'type' => 'output_text',
                            'text' => 'Hello',
                        ],
                    ],
                ],
            ],
        ]);

        $result = $this->parseResponse((string) $responseBody);

        $this->assertArrayNotHasKey('logprobs', $result->getAdditionalData());
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    /**
     * Prepares request parameters for a `gpt-5.2` model with the given configuration.
     *
     * @param array<string, mixed> $configData The model configuration data.
     * @return array<string, mixed> The prepared request parameters.
     */
    private function prepareParams(array $configData): array
    {
        $model = new OpenAiTextGenerationModel(
            new ModelMetadata('gpt-5.2', 'gpt-5.2', [CapabilityEnum::textGeneration()], []),
            new ProviderMetadata('openai', 'OpenAI', ProviderTypeEnum::cloud())
        );
        $model->setConfig(ModelConfig::fromArray($configData));

        $method = new ReflectionMethod($model, 'prepareGenerateTextParams');
        $method->setAccessible(true);

        $prompt = [new Message(MessageRoleEnum::user(), [new MessagePart('Hello')])];

        /** @var array<string, mixed> $params */
        $params = $method->invoke($model, $prompt);

        return $params;
    }

    /**
     * Parses a raw JSON response body into a GenerativeAiResult.
     *
     * @param string $responseBody The JSON-encoded response body.
     * @return GenerativeAiResult The parsed result.
     */
    private function parseResponse(string $responseBody): GenerativeAiResult
    {
        $model = new OpenAiTextGenerationModel(
            new ModelMetadata('gpt-5.2', 'gpt-5.2', [CapabilityEnum::textGeneration()], []),
            new ProviderMetadata('openai', 'OpenAI', ProviderTypeEnum::cloud())
        );

        $method = new ReflectionMethod($model, 'parseResponseToGenerativeAiResult');
        $method->setAccessible(true);

        $response = new Response(200, ['Content-Type' => 'application/json'], $responseBody);

        /** @var GenerativeAiResult $result */
        $result = $method->invoke($model, $response);

        return $result;
    }
}

